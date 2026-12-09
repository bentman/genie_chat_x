"""llama.exe runtime adapter, native HF Hub cache manager, link-only GGUF catalog, and VRAM calculator."""

from __future__ import annotations

import json
import os
import re
import shutil
import struct
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any

from app.api.chat import compute_prompt_char_budget
from app.api.geniex import get_disk_info, get_memory_info
from app.api.models import (
    _SPLIT_RE,
    ModelActionError,
    _detect_quant_tag,
    estimate_llama_fit,
)
from app.environment import (
    app_data_dir,
    build_cuda_subprocess_env,
    find_llama_binary,
    inspect_llama_binary,
    llama_hf_cache_dir,
    llama_server_command_prefix,
)
from app.runtimes.base import RuntimeAdapter, RuntimeCapabilities, validate_loopback_base_url

DEFAULT_LLAMA_HOST = os.environ.get("LLAMA_SERVER_HOST", "127.0.0.1:18182")
DEFAULT_LLAMA_BASE_URL = f"http://{DEFAULT_LLAMA_HOST}"
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_GGUF_SCALAR_SIZES = {
    0: 1,   # uint8
    1: 1,   # int8
    2: 2,   # uint16
    3: 2,   # int16
    4: 4,   # uint32
    5: 4,   # int32
    6: 4,   # float32
    7: 1,   # bool
    10: 8,  # uint64
    11: 8,  # int64
    12: 8,  # float64
}


def _read_gguf_str(fh: Any, *, file_size: int | None = None, decode: bool = True) -> str:
    raw_len = fh.read(8)
    if len(raw_len) < 8:
        raise EOFError
    length = struct.unpack("<Q", raw_len)[0]
    if file_size is not None and fh.tell() + length > file_size:
        raise EOFError
    if not decode:
        fh.seek(length, os.SEEK_CUR)
        return ""
    if length > 65_536:
        raise ValueError("GGUF string too long")
    data = fh.read(length)
    if len(data) < length:
        raise EOFError
    return data.decode("utf-8", errors="replace")


def _skip_gguf_value(
    fh: Any,
    vtype: int,
    *,
    file_size: int | None = None,
    decode_str: bool = False,
    depth: int = 0,
) -> Any:
    if vtype in _GGUF_SCALAR_SIZES:
        size = _GGUF_SCALAR_SIZES[vtype]
        if vtype in (4, 5, 10, 11):
            raw = fh.read(size)
            if len(raw) < size:
                raise EOFError
            fmt = {4: "<I", 5: "<i", 10: "<Q", 11: "<q"}[vtype]
            return struct.unpack(fmt, raw)[0]
        if file_size is not None and fh.tell() + size > file_size:
            raise EOFError
        fh.seek(size, os.SEEK_CUR)
        return None
    if vtype == 8:  # string
        return _read_gguf_str(fh, file_size=file_size, decode=decode_str)
    if vtype == 9:  # array
        if depth >= 8:
            raise ValueError("GGUF nested array depth exceeded")
        hdr = fh.read(12)
        if len(hdr) < 12:
            raise EOFError
        elem_type, count = struct.unpack("<IQ", hdr)
        if elem_type in _GGUF_SCALAR_SIZES:
            byte_len = count * _GGUF_SCALAR_SIZES[elem_type]
            if file_size is not None and fh.tell() + byte_len > file_size:
                raise EOFError
            fh.seek(byte_len, os.SEEK_CUR)
            return None
        if count > 2_000_000:
            raise ValueError("GGUF array count too large")
        if elem_type == 8:
            for _ in range(count):
                _read_gguf_str(fh, file_size=file_size, decode=False)
            return None
        for _ in range(count):
            _skip_gguf_value(fh, elem_type, file_size=file_size, decode_str=False, depth=depth + 1)
        return None
    raise ValueError(f"Unsupported GGUF value type {vtype}")


def read_gguf_metadata(path: str | Path) -> dict[str, Any]:
    """Read basic architecture, block count, KV heads, and context length from a GGUF header."""
    target = Path(path)
    if not target.is_file():
        return {}
    raw_meta: dict[str, Any] = {}
    try:
        file_size = target.stat().st_size
        with target.open("rb") as fh:
            magic = fh.read(4)
            if magic != b"GGUF":
                return {}
            hdr = fh.read(20)
            if len(hdr) < 20:
                return {}
            version, _tensor_count, kv_count = struct.unpack("<IQQ", hdr)
            if version not in (2, 3):
                return {}

            try:
                for _ in range(min(kv_count, 4096)):
                    key = _read_gguf_str(fh, file_size=file_size, decode=True)
                    raw_type = fh.read(4)
                    if len(raw_type) < 4:
                        break
                    vtype = struct.unpack("<I", raw_type)[0]
                    is_arch_str = key == "general.architecture"
                    is_target = is_arch_str or (
                        key.endswith(".block_count")
                        or key.endswith(".attention.head_count_kv")
                        or key.endswith(".attention.key_length")
                        or key.endswith(".attention.value_length")
                        or key.endswith(".context_length")
                    )
                    val = _skip_gguf_value(
                        fh,
                        vtype,
                        file_size=file_size,
                        decode_str=is_arch_str,
                    )
                    if val is not None and is_target:
                        raw_meta[key] = val
                        arch_now = str(raw_meta.get("general.architecture") or "").strip()
                        if arch_now and all(
                            f"{arch_now}.{s}" in raw_meta
                            for s in (
                                "block_count",
                                "attention.head_count_kv",
                                "attention.key_length",
                                "attention.value_length",
                                "context_length",
                            )
                        ):
                            break
            except (OSError, EOFError, ValueError, struct.error):
                # Preserve any already-parsed metadata if scanning encounters truncation or unsupported entries.
                pass
    except (OSError, EOFError, struct.error):
        pass

    arch = str(raw_meta.get("general.architecture") or "").strip()
    out: dict[str, Any] = {}
    if arch:
        out["architecture"] = arch
        for suffix, field in (
            ("block_count", "blockCount"),
            ("attention.head_count_kv", "headCountKv"),
            ("attention.key_length", "headDimK"),
            ("attention.value_length", "headDimV"),
            ("context_length", "contextLength"),
        ):
            val = raw_meta.get(f"{arch}.{suffix}")
            if isinstance(val, int) and val > 0:
                out[field] = val
    return out


_CACHE_LIST_RE = re.compile(r"^\s*\d+\.\s+(\S+)\s*$")


def parse_llama_cache_list(raw_output: str) -> list[str]:
    """Parse `llama serve --cache-list` numbered model IDs (`<owner>/<repo>:<quant>`)."""
    ids: list[str] = []
    seen: set[str] = set()
    for line in (raw_output or "").splitlines():
        m = _CACHE_LIST_RE.match(line)
        if not m:
            continue
        mid = m.group(1).strip()
        if mid and mid not in seen:
            seen.add(mid)
            ids.append(mid)
    return ids


def _hf_quant_for_path(path: Path, snap_dir: Path) -> str:
    tag = _detect_quant_tag(path.name)
    if tag == "GGUF" and path.parent != snap_dir:
        parent_tag = _detect_quant_tag(path.parent.name)
        if parent_tag != "GGUF":
            return parent_tag
    return tag


def _resolve_snapshot_dir(repo_dir: Path) -> Path | None:
    refs_main = repo_dir / "refs" / "main"
    snapshots_dir = repo_dir / "snapshots"
    if not snapshots_dir.is_dir():
        return None
    if refs_main.is_file():
        try:
            rev = refs_main.read_text(encoding="utf-8").strip()
            if rev:
                cand = (snapshots_dir / rev).resolve()
                if cand.is_dir() and cand.is_relative_to(snapshots_dir.resolve()):
                    return cand
        except OSError:
            pass
    subdirs = [d for d in snapshots_dir.iterdir() if d.is_dir()]
    subdirs.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    for sub in subdirs:
        if any(sub.rglob("*.gguf")):
            return sub
    return subdirs[0] if subdirs else None


def inspect_hf_cache_entry(
    model_id: str,
    *,
    cache_dir: Path | None = None,
) -> dict[str, Any] | None:
    """Resolve `<owner>/<repo>[:<quant>]` from llama.exe's HF Hub cache (`~/.cache/huggingface/hub`)."""
    clean = (model_id or "").strip()
    if not clean or "/" not in clean:
        return None
    if ":" in clean:
        repo, req_prec = clean.rsplit(":", 1)
    else:
        repo, req_prec = clean, ""
    if "/" not in repo:
        return None
    owner, repo_name = repo.split("/", 1)
    if not owner or not repo_name:
        return None

    root = (cache_dir or llama_hf_cache_dir()).expanduser().resolve()
    repo_dir = (root / f"models--{owner}--{repo_name}").resolve()
    if not repo_dir.is_relative_to(root) or not repo_dir.is_dir():
        return None

    snap_dir = _resolve_snapshot_dir(repo_dir)
    if snap_dir is None:
        return None

    all_ggufs = sorted([p for p in snap_dir.rglob("*.gguf") if p.is_file()], key=lambda p: p.name.lower())
    proj_files = [p for p in all_ggufs if "mmproj" in p.name.lower()]
    main_files = [p for p in all_ggufs if "mmproj" not in p.name.lower()]
    if not main_files:
        return None

    if req_prec:
        matched = [p for p in main_files if _hf_quant_for_path(p, snap_dir).upper() == req_prec.upper()]
        if not matched:
            matched = [p for p in main_files if req_prec.lower() in p.name.lower()]
        if not matched and req_prec.upper() in {"DEFAULT", "GGUF"}:
            distinct_tags = {_hf_quant_for_path(p, snap_dir) for p in main_files}
            if len(distinct_tags) == 1:
                matched = main_files
        if not matched:
            return None
        precision = req_prec
    else:
        first_tag = _hf_quant_for_path(main_files[0], snap_dir)
        matched = [p for p in main_files if _hf_quant_for_path(p, snap_dir) == first_tag]
        precision = first_tag

    chosen_mmproj = min(proj_files, key=lambda p: p.stat().st_size) if proj_files else None
    total_bytes = sum(p.stat().st_size for p in matched) + (chosen_mmproj.stat().st_size if chosen_mmproj else 0)
    meta = read_gguf_metadata(matched[0])
    return {
        "id": f"{repo}:{precision}",
        "name": repo,
        "precision": precision,
        "type": "vlm" if chosen_mmproj else "llm",
        "runtime": "llama.cpp",
        "source": "hf_cache",
        "managed": True,
        "entryPath": str(matched[0]),
        "files": [str(p) for p in matched],
        "mmprojPath": str(chosen_mmproj) if chosen_mmproj else None,
        "sizeBytes": total_bytes,
        "ggufMeta": meta,
        "repoDir": str(repo_dir),
        "snapshotDir": str(snap_dir),
    }


def _scan_hf_cache_ids(root: Path) -> list[str]:
    if not root.is_dir():
        return []
    ids: list[str] = []
    for repo_dir in sorted(root.glob("models--*"), key=lambda p: p.name.lower()):
        if not repo_dir.is_dir():
            continue
        rest = repo_dir.name[len("models--"):]
        if "--" not in rest:
            continue
        owner, repo_name = rest.split("--", 1)
        snap_dir = _resolve_snapshot_dir(repo_dir)
        if snap_dir is None:
            continue
        main_files = sorted(
            [p for p in snap_dir.rglob("*.gguf") if p.is_file() and "mmproj" not in p.name.lower()],
            key=lambda p: p.name.lower(),
        )
        seen_quants: list[str] = []
        for p in main_files:
            q = _hf_quant_for_path(p, snap_dir)
            if q not in seen_quants:
                seen_quants.append(q)
                ids.append(f"{owner}/{repo_name}:{q}")
    return ids


def list_hf_cached_models(
    binary: str | None = None,
    *,
    cache_dir: Path | None = None,
    use_cache_env: bool = False,
) -> list[dict[str, Any]]:
    """List HF-cached GGUF models via `llama serve --cache-list` (with direct HF cache scan fallback)."""
    root = (cache_dir or llama_hf_cache_dir()).expanduser().resolve()
    cached_ids: list[str] = []

    if binary and Path(binary).is_file():
        env = None
        if use_cache_env:
            env = os.environ.copy()
            env["LLAMA_CACHE"] = str(root)
        try:
            proc = subprocess.run(
                [*llama_server_command_prefix(binary), "--cache-list"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=8,
                env=env,
                creationflags=_CREATE_NO_WINDOW,
                check=False,
            )
            if proc.returncode == 0:
                cached_ids = parse_llama_cache_list(proc.stdout)
        except (OSError, subprocess.SubprocessError):
            cached_ids = []

    if not cached_ids:
        cached_ids = _scan_hf_cache_ids(root)

    grouped: dict[str, dict[str, Any]] = {}
    for mid in cached_ids:
        entry = inspect_hf_cache_entry(mid, cache_dir=root)
        if not entry:
            continue
        name = str(entry["name"])
        prec = str(entry["precision"])
        bucket = grouped.setdefault(
            name,
            {
                "name": name,
                "sizeBytes": 0,
                "runtime": "llama.cpp",
                "type": str(entry.get("type") or "llm"),
                "precisions": [],
                "variants": {},
            },
        )
        if entry.get("type") == "vlm":
            bucket["type"] = "vlm"
        if prec not in bucket["precisions"]:
            bucket["precisions"].append(prec)
        bucket["sizeBytes"] += int(entry.get("sizeBytes") or 0)
        bucket["variants"][prec] = {
            "id": entry["id"],
            "managed": True,
            "source": "hf_cache",
            "missingOnDisk": False,
            "entryPath": str(entry["entryPath"]),
            "sizeBytes": int(entry.get("sizeBytes") or 0),
            "ggufMeta": entry.get("ggufMeta") or {},
        }
    return list(grouped.values())


def remove_hf_cached_model(
    target: str,
    *,
    allow_whole_model: bool = False,
    cache_dir: Path | None = None,
) -> bool:
    """Safely remove one `<repo>:<quant>` variant (or whole repo) from the HF Hub cache."""
    clean = (target or "").strip()
    if not clean or "/" not in clean:
        return False
    repo_part = clean.rsplit(":", 1)[0] if ":" in clean else clean
    if "/" not in repo_part:
        return False
    owner, repo_name = repo_part.split("/", 1)
    root = (cache_dir or llama_hf_cache_dir()).expanduser().resolve()
    repo_dir = (root / f"models--{owner}--{repo_name}").resolve()
    if not repo_dir.is_relative_to(root) or not repo_dir.is_dir():
        return False

    if allow_whole_model and ":" not in clean:
        shutil.rmtree(repo_dir)
        return True

    entry = inspect_hf_cache_entry(clean, cache_dir=root)
    if not entry:
        return False

    snap_dir = Path(str(entry["snapshotDir"]))
    blobs_dir = (repo_dir / "blobs").resolve()
    candidate_blobs: set[Path] = set()

    for raw_f in entry.get("files") or []:
        fp = Path(str(raw_f))
        try:
            if fp.is_symlink():
                resolved_blob = fp.resolve()
                if resolved_blob.is_relative_to(blobs_dir):
                    candidate_blobs.add(resolved_blob)
            fp.unlink(missing_ok=True)
        except OSError:
            pass

    remaining_weights = [
        p for p in snap_dir.rglob("*.gguf") if p.is_file() and "mmproj" not in p.name.lower()
    ]
    if not remaining_weights:
        shutil.rmtree(repo_dir)
        return True

    if candidate_blobs and (repo_dir / "snapshots").is_dir():
        still_referenced: set[Path] = set()
        for other in (repo_dir / "snapshots").rglob("*"):
            if other.is_symlink():
                try:
                    still_referenced.add(other.resolve())
                except OSError:
                    pass
        for blob in candidate_blobs - still_referenced:
            try:
                if blob.is_relative_to(blobs_dir):
                    blob.unlink(missing_ok=True)
            except OSError:
                pass
    return True


class GgufModelStore:
    """Thread-safe link-in-place JSON catalog for optional local GGUF models (never copies or deletes user files)."""

    def __init__(self, *, catalog_path: Path | None = None) -> None:
        self.catalog_path = catalog_path or (app_data_dir() / "gguf_models.json")
        self._lock = threading.Lock()

    def _read_unlocked(self) -> list[dict[str, Any]]:
        if not self.catalog_path.is_file():
            return []
        try:
            data = json.loads(self.catalog_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [item for item in data if isinstance(item, dict) and item.get("id")]
        except (OSError, json.JSONDecodeError):
            pass
        return []

    def _write_unlocked(self, entries: list[dict[str, Any]]) -> None:
        self.catalog_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.catalog_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(entries, indent=2), encoding="utf-8")
        tmp.replace(self.catalog_path)

    def _upsert(self, entry: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            entries = self._read_unlocked()
            entries = [e for e in entries if e.get("id") != entry["id"]]
            entries.insert(0, entry)
            self._write_unlocked(entries)
        return dict(entry)

    def register_local(
        self,
        *,
        name: str,
        local_path: str,
        model_type: str = "llm",
    ) -> dict[str, Any]:
        clean_name = (name or "").strip().strip("/")
        if not clean_name:
            raise ModelActionError("Model name is required.")
        slug = clean_name if "/" in clean_name else f"local/{clean_name}"

        raw = (local_path or "").strip().strip('"')
        if not raw:
            raise ModelActionError("Local path to a .gguf file or folder is required.")
        src = Path(raw)
        if not src.exists():
            raise ModelActionError(f"Local path does not exist: {raw}")

        mtype = (model_type or "llm").strip().lower()
        if mtype not in {"llm", "vlm"}:
            raise ModelActionError("model_type must be 'llm' or 'vlm'.")

        weight_files: list[Path] = []
        mmproj_file: Path | None = None

        if src.is_file():
            if src.suffix.lower() != ".gguf":
                raise ModelActionError("Selected local file must have a .gguf extension.")
            if "mmproj" in src.name.lower():
                raise ModelActionError("Select the primary model .gguf file, not only the mmproj projector.")
            if _SPLIT_RE.search(src.name):
                prefix = _SPLIT_RE.sub("", src.name)
                weight_files = sorted(
                    [
                        p for p in src.parent.glob("*.gguf")
                        if p.is_file() and _SPLIT_RE.sub("", p.name) == prefix and "mmproj" not in p.name.lower()
                    ],
                    key=lambda p: p.name.lower(),
                )
            else:
                weight_files = [src]
            proj_candidates = sorted(
                [p for p in src.parent.glob("*mmproj*.gguf") if p.is_file()],
                key=lambda p: p.stat().st_size,
            )
            if proj_candidates:
                mmproj_file = proj_candidates[0]
        else:
            all_ggufs = sorted([p for p in src.glob("*.gguf") if p.is_file()], key=lambda p: p.name.lower())
            if not all_ggufs:
                raise ModelActionError(f"No .gguf files found in folder: {raw}")
            proj_candidates = [p for p in all_ggufs if "mmproj" in p.name.lower()]
            main_candidates = [p for p in all_ggufs if "mmproj" not in p.name.lower()]
            if not main_candidates:
                raise ModelActionError(f"Only mmproj file(s) found in folder: {raw}")
            stems = {_SPLIT_RE.sub("", p.name) for p in main_candidates}
            if len(stems) > 1:
                raise ModelActionError(
                    "Folder contains multiple distinct GGUF models/quants; select the specific .gguf file instead."
                )
            weight_files = main_candidates
            if proj_candidates:
                mmproj_file = min(proj_candidates, key=lambda p: p.stat().st_size)

        precision = _detect_quant_tag(weight_files[0].name)
        if mmproj_file and mtype == "llm":
            mtype = "vlm"

        # Link-in-place only (zero disk copy; removing never touches user files).
        resolved_files = [str(p.resolve()) for p in weight_files]
        total_size = sum(Path(f).stat().st_size for f in resolved_files) + (
            mmproj_file.stat().st_size if mmproj_file else 0
        )
        meta = read_gguf_metadata(resolved_files[0])
        entry = {
            "id": f"{slug}:{precision}",
            "name": slug,
            "precision": precision,
            "type": mtype,
            "runtime": "llama.cpp",
            "entryPath": resolved_files[0],
            "files": resolved_files,
            "mmprojPath": str(mmproj_file.resolve()) if mmproj_file else None,
            "sizeBytes": total_size,
            "managed": False,
            "ggufMeta": meta,
            "createdAt": time.time(),
        }
        return self._upsert(entry)

    def get_entry(self, model_id: str) -> dict[str, Any] | None:
        with self._lock:
            for item in self._read_unlocked():
                if item.get("id") == model_id:
                    return dict(item)
            return None

    def list_installed_models(self) -> list[dict[str, Any]]:
        with self._lock:
            entries = self._read_unlocked()

        grouped: dict[str, dict[str, Any]] = {}
        for item in entries:
            name = str(item.get("name") or "")
            prec = str(item.get("precision") or "")
            if not name or not prec:
                continue
            entry_path = Path(str(item.get("entryPath") or ""))
            exists = entry_path.is_file()
            bucket = grouped.setdefault(
                name,
                {
                    "name": name,
                    "sizeBytes": 0,
                    "runtime": "llama.cpp",
                    "type": str(item.get("type") or "llm"),
                    "precisions": [],
                    "variants": {},
                },
            )
            if prec not in bucket["precisions"]:
                bucket["precisions"].append(prec)
            bucket["sizeBytes"] += int(item.get("sizeBytes") or 0)
            bucket["variants"][prec] = {
                "id": item["id"],
                "managed": False,
                "source": "linked",
                "missingOnDisk": not exists,
                "entryPath": str(entry_path),
                "sizeBytes": int(item.get("sizeBytes") or 0),
                "ggufMeta": item.get("ggufMeta") or {},
            }
        return list(grouped.values())

    def remove_model(self, target: str, *, allow_whole_model: bool = False) -> bool:
        """Unlink a local GGUF entry without touching files on disk; returns True if removed."""
        clean = (target or "").strip()
        if not clean:
            raise ModelActionError("Model target cannot be empty.")
        removed_any = False
        with self._lock:
            entries = self._read_unlocked()
            kept: list[dict[str, Any]] = []
            for item in entries:
                match = (item.get("id") == clean) if not allow_whole_model else (
                    item.get("id") == clean or item.get("name") == clean
                )
                if match:
                    removed_any = True
                else:
                    kept.append(item)
            if removed_any:
                self._write_unlocked(kept)
        return removed_any


class LlamaCppAdapter(RuntimeAdapter):
    """Runtime adapter for Windows x64 llama.exe (`llama serve` / `llama download`) in CUDA or CPU mode."""

    def __init__(
        self,
        *,
        mode: str,
        gguf_store: GgufModelStore,
        hf_cache_dir: Path | None = None,
        base_url: str = DEFAULT_LLAMA_BASE_URL,
        binary_path: str | None = None,
        context_override: int | None = None,
    ) -> None:
        if mode not in {"cuda", "cpu"}:
            raise ValueError(f"Unsupported LlamaCppAdapter mode: {mode}")
        self.mode = mode
        self.runtime_id = f"llama-{mode}"
        self.display_name = "llama.cpp (NVIDIA CUDA)" if mode == "cuda" else "llama.cpp (x64 CPU)"
        self.gguf_store = gguf_store
        self._custom_hf_cache_dir = hf_cache_dir
        self.base_url = validate_loopback_base_url(base_url, f"{self.runtime_id} URL")
        self.binary_path = binary_path
        self.context_override = context_override

        self._lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self._stderr_tail: deque[str] = deque(maxlen=40)
        self._loaded_model: str | None = None
        self._active_ctx_len: int | None = None
        self._loaded_launch_signature: tuple[Any, ...] | None = None
        self._load_state: str = "idle"
        self._last_error: str | None = None
        self._supports_reasoning_flag: bool | None = None
        self._supports_reasoning_budget: bool | None = None
        self._supports_flash_attn: bool | None = None
        self._supports_kv_type_k: bool | None = None
        self._supports_kv_type_v: bool | None = None

    @property
    def hf_cache_dir(self) -> Path:
        return self._custom_hf_cache_dir or llama_hf_cache_dir()

    def capabilities(self) -> RuntimeCapabilities:
        return RuntimeCapabilities(
            supportsAihub=False,
            supportsHfGguf=True,
            supportsLocalImport=False,
            supportsLocalLink=True,
            supportsMultiModel=False,
            supportsThink=True,
            supportsGpuOffload=self.mode == "cuda",
            supportsContextOverride=True,
        )

    def _resolve_binary(self, env_report: dict[str, Any] | None = None) -> str | None:
        if self.binary_path and Path(self.binary_path).is_file():
            return self.binary_path
        if env_report:
            rt = (env_report.get("runtimes") or {}).get(self.runtime_id) or {}
            binary = rt.get("binary") or {}
            if rt.get("status") == "detected" and binary.get("path"):
                return str(binary["path"])
        return find_llama_binary(self.binary_path)

    def _probe_health(self, timeout: float = 1.2) -> tuple[bool, bool, list[str]]:
        """Return (reachable, ready_200, model_ids)."""
        reachable = False
        ready = False
        try:
            req = urllib.request.Request(f"{self.base_url}/health", headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                reachable = True
                ready = resp.status == 200
        except urllib.error.HTTPError as exc:
            reachable = True
            ready = exc.code == 200
        except (urllib.error.URLError, TimeoutError, OSError):
            return False, False, []

        models: list[str] = []
        try:
            req_m = urllib.request.Request(f"{self.base_url}/v1/models", headers={"Accept": "application/json"})
            with urllib.request.urlopen(req_m, timeout=timeout) as resp:
                if resp.status == 200:
                    payload = json.loads(resp.read().decode("utf-8"))
                    models = [
                        str(item["id"])
                        for item in payload.get("data", [])
                        if isinstance(item, dict) and item.get("id")
                    ]
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            pass
        return reachable, ready, models

    def _probe_live_context(self, timeout: float = 0.6) -> int | None:
        """Query `llama serve` /props for the actual allocated KV-cache n_ctx."""
        try:
            req = urllib.request.Request(f"{self.base_url}/props", headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if resp.status != 200:
                    return None
                payload = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
            return None
        if not isinstance(payload, dict):
            return None
        gen = payload.get("default_generation_settings")
        raw_ctx = gen.get("n_ctx") if isinstance(gen, dict) else payload.get("n_ctx")
        try:
            n_ctx = int(raw_ctx)
        except (TypeError, ValueError):
            return None
        return n_ctx if 512 <= n_ctx <= 262_144 else None

    def is_owned_running(self) -> bool:
        with self._lock:
            return self._process is not None and self._process.poll() is None

    def get_status(self, env_report: dict[str, Any] | None = None) -> dict[str, Any]:
        rt_env = ((env_report or {}).get("runtimes") or {}).get(self.runtime_id) or {}
        rt_status = str(rt_env.get("status") or ("detected" if self._resolve_binary(env_report) else "missing"))
        reachable, ready, external_models = self._probe_health()
        owned = self.is_owned_running()
        external = bool(reachable and not owned)
        gpus = (env_report or {}).get("gpus") or []
        nv_gpu = next((g for g in gpus if isinstance(g, dict) and g.get("vendor") == "nvidia"), None)
        binary = self._resolve_binary(env_report)
        bin_meta = rt_env.get("binary") or (inspect_llama_binary(binary) if binary else None)

        if owned and ready:
            load_state = "ready"
        elif owned and reachable:
            load_state = "loading"
        elif external and ready:
            load_state = "ready"
        else:
            load_state = self._load_state

        return {
            "activeRuntime": self.runtime_id,
            "runtimeLabel": self.display_name,
            "runtimeStatus": rt_status,
            "runtimeReason": rt_env.get("reason") or "",
            "geniexInstalled": False,
            "cliVersion": (bin_meta or {}).get("version"),
            "binaryPath": binary,
            "binaryMissing": binary is None,
            "cudaToolkit": (env_report or {}).get("cudaToolkit"),
            "serverRunning": reachable and ready,
            "serverReachable": reachable,
            "ownedByApp": owned,
            "externalServer": external,
            "geniexBaseUrl": self.base_url,
            "runtimeBaseUrl": self.base_url,
            "servingModels": external_models if external else ([self._loaded_model] if self._loaded_model and ready else []),
            "loadedModel": (external_models[0] if (external and external_models) else self._loaded_model),
            "loadedDevice": ("CUDA" if self.mode == "cuda" else "CPU") if (reachable and ready) else None,
            "contextLength": self._active_ctx_len or self.context_override,
            "keepAliveSeconds": None,
            "loadState": load_state,
            "lastError": self._last_error,
            "gpu": nv_gpu,
            "memory": (env_report or {}).get("memory") or get_memory_info(),
            "disk": get_disk_info(self.hf_cache_dir),
            "capabilities": self.capabilities().to_dict(),
        }

    def _probe_cli_flags(self, binary: str) -> None:
        if None not in (
            self._supports_reasoning_flag,
            self._supports_reasoning_budget,
            self._supports_flash_attn,
            self._supports_kv_type_k,
            self._supports_kv_type_v,
        ):
            return
        help_text = ""
        try:
            proc = subprocess.run(
                [*llama_server_command_prefix(binary), "--help"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=4,
                creationflags=_CREATE_NO_WINDOW,
                check=False,
            )
            help_text = proc.stdout or ""
        except (OSError, subprocess.SubprocessError):
            help_text = ""
        if self._supports_reasoning_flag is None:
            self._supports_reasoning_flag = "--reasoning-format" in help_text
        if self._supports_reasoning_budget is None:
            self._supports_reasoning_budget = "--reasoning-budget" in help_text
        if self._supports_flash_attn is None:
            self._supports_flash_attn = "--flash-attn" in help_text
        if self._supports_kv_type_k is None:
            self._supports_kv_type_k = "--cache-type-k" in help_text
        if self._supports_kv_type_v is None:
            self._supports_kv_type_v = "--cache-type-v" in help_text

    def _supports_reasoning_format(self, binary: str) -> bool:
        self._probe_cli_flags(binary)
        return bool(self._supports_reasoning_flag)

    def _resolve_launch_flags(
        self,
        binary: str,
        ctx_len: int,
        profile: dict[str, Any] | None = None,
    ) -> tuple[list[str], tuple[Any, ...], list[str]]:
        self._probe_cli_flags(binary)
        extra: list[str] = []
        disclosures: list[str] = []

        think_cfg = profile.get("think") if isinstance(profile, dict) and isinstance(profile.get("think"), dict) else {}
        llama_cfg = profile.get("llama") if isinstance(profile, dict) and isinstance(profile.get("llama"), dict) else {}

        think_supported = think_cfg.get("supported")
        prof_budget = think_cfg.get("reasoningBudget")
        reasoning_fmt_eff: str | None = None
        reasoning_budget_eff: int | None = None

        if self._supports_reasoning_flag:
            if think_supported is False:
                reasoning_fmt_eff = "none"
                extra.extend(["--reasoning-format", "none"])
                if isinstance(prof_budget, int):
                    disclosures.append(
                        f"reasoningBudget ({prof_budget}) ignored because Think is unsupported for this model."
                    )
            else:
                reasoning_fmt_eff = "auto"
                extra.extend(["--reasoning-format", "auto"])
                if self._supports_reasoning_budget:
                    think_budget = (
                        int(prof_budget)
                        if isinstance(prof_budget, int)
                        else (3072 if ctx_len >= 16384 else (2048 if ctx_len >= 8192 else 1280))
                    )
                    reasoning_budget_eff = think_budget
                    extra.extend(["--reasoning-budget", str(think_budget)])
                elif isinstance(prof_budget, int):
                    disclosures.append(
                        f"Installed llama.exe does not support --reasoning-budget; custom budget ({prof_budget}) was not applied."
                    )
        elif isinstance(prof_budget, int):
            disclosures.append(
                f"Installed llama.exe does not support --reasoning-budget; custom budget ({prof_budget}) was not applied."
            )

        flash_cfg = llama_cfg.get("flashAttn")
        kv_k_cfg = llama_cfg.get("kvCacheTypeK")
        kv_v_cfg = llama_cfg.get("kvCacheTypeV")
        flash_eff: str | None = None
        kv_k_eff: str | None = None
        kv_v_eff: str | None = None

        kv_v_to_apply = kv_v_cfg if kv_v_cfg in ("f16", "q8_0") else None
        if kv_v_to_apply == "q8_0" and flash_cfg == "off":
            disclosures.append(
                "KV cache V quantization (q8_0) requires Flash Attention; skipped because flashAttn is 'off'."
            )
            kv_v_to_apply = None

        if kv_v_to_apply == "q8_0" and flash_cfg in (None, "auto"):
            if self._supports_flash_attn:
                flash_to_apply: str | None = "on"
            else:
                disclosures.append(
                    "Installed llama.exe does not support --flash-attn; skipped kvCacheTypeV='q8_0'."
                )
                flash_to_apply = None
                kv_v_to_apply = None
        else:
            flash_to_apply = flash_cfg if flash_cfg in ("on", "off") else None

        if flash_to_apply:
            if self._supports_flash_attn:
                extra.extend(["-fa", flash_to_apply])
                flash_eff = flash_to_apply
            else:
                disclosures.append(
                    f"Installed llama.exe does not support --flash-attn; flashAttn='{flash_to_apply}' was not applied."
                )

        if kv_k_cfg in ("f16", "q8_0"):
            if self._supports_kv_type_k:
                extra.extend(["-ctk", str(kv_k_cfg)])
                kv_k_eff = str(kv_k_cfg)
            else:
                disclosures.append(
                    f"Installed llama.exe does not support --cache-type-k; kvCacheTypeK='{kv_k_cfg}' was not applied."
                )

        if kv_v_to_apply:
            if self._supports_kv_type_v:
                extra.extend(["-ctv", str(kv_v_to_apply)])
                kv_v_eff = str(kv_v_to_apply)
            else:
                disclosures.append(
                    f"Installed llama.exe does not support --cache-type-v; kvCacheTypeV='{kv_v_to_apply}' was not applied."
                )

        sig_part = (reasoning_fmt_eff, reasoning_budget_eff, flash_eff, kv_k_eff, kv_v_eff)
        return extra, sig_part, disclosures

    def _build_launch_command(
        self,
        *,
        binary: str,
        entry: dict[str, Any],
        host: str,
        port: int,
        ctx_len: int,
        gpu_layers: int,
        threads: int,
        model: str,
        profile: dict[str, Any] | None = None,
    ) -> list[str]:
        cmd = llama_server_command_prefix(binary)
        if entry.get("source") == "hf_cache":
            cmd.extend(["-hf", model, "--offline"])
        else:
            cmd.extend(["-m", str(entry["entryPath"])])
            mmproj = entry.get("mmprojPath")
            if mmproj and Path(str(mmproj)).is_file():
                cmd.extend(["--mmproj", str(mmproj)])
        cmd.extend(
            [
                "--host",
                host,
                "--port",
                str(port),
                "-c",
                str(ctx_len),
                "-ngl",
                str(gpu_layers),
                "-t",
                str(threads),
                "--alias",
                model,
            ]
        )
        extra, _, _ = self._resolve_launch_flags(binary, ctx_len, profile)
        cmd.extend(extra)
        return cmd

    def _drain_stderr(self, pipe: Any) -> None:
        try:
            for raw in iter(pipe.readline, b""):
                line = raw.decode("utf-8", errors="replace").strip()
                if line:
                    self._stderr_tail.append(line)
        except Exception:
            pass
        finally:
            try:
                pipe.close()
            except Exception:
                pass

    def _compute_launch_params(
        self,
        entry: dict[str, Any],
        env_report: dict[str, Any] | None,
        profile: dict[str, Any] | None = None,
    ) -> tuple[int, int, int, list[str]]:
        """Compute (ctx_len, gpu_layers, threads, disclosures) from hardware, GGUF metadata, and profile."""
        disclosures: list[str] = []
        mem = (env_report or {}).get("memory") or get_memory_info()
        gpus = (env_report or {}).get("gpus") or []
        nv_gpu = next((g for g in gpus if isinstance(g, dict) and g.get("vendor") == "nvidia"), None)
        rec = (env_report or {}).get("recommendation") or {}

        prof_ctx = profile.get("contextSize") if isinstance(profile, dict) else None
        has_prof_ctx = isinstance(prof_ctx, int) and prof_ctx > 0
        default_ctx = int(prof_ctx) if has_prof_ctx else int(self.context_override or rec.get("recommendedContext") or 4096)

        meta = entry.get("ggufMeta") or {}
        if isinstance(meta.get("contextLength"), int) and meta["contextLength"] > 0:
            max_model_ctx = int(meta["contextLength"])
            if default_ctx > max_model_ctx:
                if has_prof_ctx:
                    disclosures.append(
                        f"Profile contextSize ({default_ctx}) exceeded model maximum ({max_model_ctx}); clamped to {max_model_ctx}."
                    )
                default_ctx = max_model_ctx

        llama_cfg = profile.get("llama") if isinstance(profile, dict) and isinstance(profile.get("llama"), dict) else {}
        fit = estimate_llama_fit(
            int(entry.get("sizeBytes") or 0),
            runtime_id=self.runtime_id,
            avail_phys_bytes=int(mem["availBytes"]),
            total_phys_bytes=int(mem["totalBytes"]),
            total_vram_bytes=(nv_gpu or {}).get("totalVramBytes") if nv_gpu else None,
            free_vram_bytes=(nv_gpu or {}).get("freeVramBytes") if nv_gpu else None,
            context_length=default_ctx,
            model_name=str(entry.get("name") or ""),
            quant=str(entry.get("precision") or ""),
            layer_count=meta.get("blockCount") if isinstance(meta.get("blockCount"), int) else None,
            architecture=str(meta.get("architecture") or ""),
            head_count_kv=meta.get("headCountKv") if isinstance(meta.get("headCountKv"), int) else None,
            head_dim_k=meta.get("headDimK") if isinstance(meta.get("headDimK"), int) else None,
            head_dim_v=meta.get("headDimV") if isinstance(meta.get("headDimV"), int) else None,
            kv_type_k=llama_cfg.get("kvCacheTypeK"),
            kv_type_v=llama_cfg.get("kvCacheTypeV"),
        )

        if has_prof_ctx or self.context_override:
            ctx_len = default_ctx
        else:
            ctx_len = int(fit.get("recommendedContext") or default_ctx)

        prof_ngl = llama_cfg.get("gpuLayers")
        if self.mode == "cpu":
            gpu_layers = 0
            if isinstance(prof_ngl, int) and prof_ngl > 0:
                disclosures.append(
                    f"Profile llama.gpuLayers ({prof_ngl}) ignored on CPU runtime (using 0 GPU layers)."
                )
        elif isinstance(prof_ngl, int):
            gpu_layers = prof_ngl
        else:
            gpu_layers = int(fit.get("recommendedGpuLayers") or 0)

        cpu_info = (env_report or {}).get("cpu") or {}
        physical = cpu_info.get("physicalCores")
        logical = int(cpu_info.get("logicalCores") or os.cpu_count() or 4)
        threads = int(physical) if isinstance(physical, int) and physical > 0 else max(2, min(16, logical // 2 or 2))
        return ctx_len, gpu_layers, threads, disclosures

    def _format_launch_error(self, code: int | None) -> str:
        tail = " | ".join(list(self._stderr_tail)[-8:])
        lower = tail.lower()
        if "out of memory" in lower or "cudaerrormemoryallocation" in lower or "failed to allocate" in lower:
            return (
                "Insufficient GPU VRAM or system memory to load this model at the configured context/offload. "
                f"Try a smaller quant (e.g., Q4_K_M / Q4_K_S) or CPU mode. ({tail})"
            )
        if "cuda" in lower and ("driver" in lower or "no kernel image" in lower or "not supported" in lower):
            return f"CUDA runtime/driver incompatibility starting llama serve: {tail}"
        return tail or f"llama serve exited early with code {code}"

    def _lookup_entry(self, model: str) -> dict[str, Any] | None:
        # Match list_installed_models() precedence: live HF Hub cache takes priority over linked catalog.
        return (
            inspect_hf_cache_entry(model, cache_dir=self.hf_cache_dir)
            or self.gguf_store.get_entry(model)
        )

    def ensure_started(
        self,
        *,
        app_origin: str | None = None,
        model: str | None = None,
        env_report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        reachable, ready, external_models = self._probe_health()
        if reachable and not self.is_owned_running():
            # External llama.exe server already running — never interrupt or replace it.
            return self.get_status(env_report)

        if not model:
            installed = self.list_installed_models()
            if installed:
                first = installed[0]
                precs = first.get("precisions") or []
                if precs:
                    model = f"{first['name']}:{precs[0]}"
        if not model:
            raise RuntimeError("Select or download a GGUF model first before starting llama.exe serve.")

        self.prepare_model(model, env_report=env_report)
        return self.get_status(env_report)

    def _describe_unapplied_external_launch_settings(self, profile: dict[str, Any] | None) -> list[str]:
        if not isinstance(profile, dict):
            return []
        unapplied: list[str] = []
        if profile.get("contextSize") is not None:
            unapplied.append("contextSize")
        think_cfg = profile.get("think") if isinstance(profile.get("think"), dict) else {}
        if think_cfg.get("reasoningBudget") is not None:
            unapplied.append("reasoningBudget")
        llama_cfg = profile.get("llama") if isinstance(profile.get("llama"), dict) else {}
        for field in ("gpuLayers", "flashAttn", "kvCacheTypeK", "kvCacheTypeV"):
            if llama_cfg.get(field) is not None:
                unapplied.append(field)
        if not unapplied:
            return []
        return [
            "Using externally running llama server (never restarted); profile launch settings not applied: "
            + ", ".join(unapplied)
            + "."
        ]

    def prepare_model(
        self,
        model: str,
        *,
        env_report: dict[str, Any] | None = None,
        wait_seconds: float = 60.0,
        profile: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Ensure the requested GGUF model is loaded in owned `llama serve` (or served externally)."""
        reachable, ready, external_models = self._probe_health()
        if reachable and not self.is_owned_running():
            if not ready:
                raise RuntimeError("External llama serve is currently loading a model; please wait and retry.")
            return {
                "ready": True,
                "model": external_models[0] if external_models else model,
                "externalServer": True,
                "switched": False,
                "disclosures": self._describe_unapplied_external_launch_settings(profile),
            }

        entry = self._lookup_entry(model)
        if not entry:
            raise ModelActionError(f"Model '{model}' is not found in the Hugging Face cache or linked GGUF catalog.")
        entry_path = Path(str(entry.get("entryPath") or ""))
        if not entry_path.is_file():
            raise ModelActionError(f"Model file missing on disk: {entry_path}")

        binary = self._resolve_binary(env_report)
        if not binary:
            rt_reason = ((env_report or {}).get("runtimes") or {}).get(self.runtime_id, {}).get("reason")
            raise FileNotFoundError(rt_reason or f"Compatible llama.exe for {self.runtime_id} was not found.")

        ctx_len, gpu_layers, threads, param_disclosures = self._compute_launch_params(
            entry,
            env_report,
            profile=profile,
        )
        extra_flags, sig_part, flag_disclosures = self._resolve_launch_flags(binary, ctx_len, profile=profile)
        launch_disclosures = [*param_disclosures, *flag_disclosures]
        launch_sig = (model, ctx_len, gpu_layers, sig_part)

        if self.is_owned_running() and self._loaded_launch_signature == launch_sig and ready:
            return {
                "ready": True,
                "model": model,
                "switched": False,
                "contextLength": ctx_len,
                "gpuLayers": gpu_layers,
                "disclosures": launch_disclosures,
            }

        self.stop_owned()

        parsed = urllib.parse.urlsplit(self.base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 18182

        cmd = llama_server_command_prefix(binary)
        if entry.get("source") == "hf_cache":
            cmd.extend(["-hf", model, "--offline"])
        else:
            cmd.extend(["-m", str(entry["entryPath"])])
            mmproj = entry.get("mmprojPath")
            if mmproj and Path(str(mmproj)).is_file():
                cmd.extend(["--mmproj", str(mmproj)])
        cmd.extend(
            [
                "--host",
                host,
                "--port",
                str(port),
                "-c",
                str(ctx_len),
                "-ngl",
                str(gpu_layers),
                "-t",
                str(threads),
                "--alias",
                model,
            ]
        )
        cmd.extend(extra_flags)

        self._stderr_tail.clear()
        self._last_error = None
        self._load_state = "loading"

        sub_env = build_cuda_subprocess_env((env_report or {}).get("cudaToolkit")) if self.mode == "cuda" else None
        if self._custom_hf_cache_dir is not None:
            sub_env = dict(sub_env or os.environ)
            sub_env["LLAMA_CACHE"] = str(self._custom_hf_cache_dir.resolve())
        bin_parent = Path(binary).parent
        proc_cwd = None if "windowsapps" in str(bin_parent).lower() else str(bin_parent)
        with self._lock:
            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                stdin=subprocess.DEVNULL,
                cwd=proc_cwd,
                env=sub_env,
                creationflags=_CREATE_NO_WINDOW,
            )
            proc = self._process
            if proc.stderr is not None:
                threading.Thread(target=self._drain_stderr, args=(proc.stderr,), daemon=True).start()

        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            r_reach, r_ready, _ = self._probe_health(timeout=1.0)
            if r_reach and r_ready:
                self._loaded_model = model
                self._active_ctx_len = ctx_len
                self._loaded_launch_signature = launch_sig
                self._load_state = "ready"
                return {
                    "ready": True,
                    "model": model,
                    "switched": True,
                    "contextLength": ctx_len,
                    "gpuLayers": gpu_layers,
                    "disclosures": launch_disclosures,
                }
            if proc.poll() is not None:
                err = self._format_launch_error(proc.returncode)
                self._load_state = "error"
                self._last_error = err
                self.stop_owned()
                raise RuntimeError(err)
            time.sleep(0.35)

        self._load_state = "error"
        self._last_error = "Timed out waiting for llama serve to finish loading the model."
        self.stop_owned()
        raise TimeoutError(self._last_error)

    def stop_owned(self) -> dict[str, Any]:
        with self._lock:
            proc = self._process
            self._process = None

        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=4)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)

        self._loaded_model = None
        self._active_ctx_len = None
        self._loaded_launch_signature = None
        if self._load_state != "error":
            self._load_state = "idle"
        return {"stopped": True}

    def list_installed_models(self) -> list[dict[str, Any]]:
        binary = self._resolve_binary()
        hf_models = list_hf_cached_models(
            binary,
            cache_dir=self.hf_cache_dir,
            use_cache_env=self._custom_hf_cache_dir is not None,
        )
        linked_models = self.gguf_store.list_installed_models()

        by_name: dict[str, dict[str, Any]] = {}
        models: list[dict[str, Any]] = []
        for src_list in (hf_models, linked_models):
            for item in src_list:
                name = str(item["name"])
                existing = by_name.get(name)
                if existing is None:
                    copied = {
                        **item,
                        "precisions": list(item.get("precisions") or []),
                        "variants": dict(item.get("variants") or {}),
                    }
                    by_name[name] = copied
                    models.append(copied)
                else:
                    if item.get("type") == "vlm":
                        existing["type"] = "vlm"
                    for p in item.get("precisions") or []:
                        if p not in existing["precisions"]:
                            existing["precisions"].append(p)
                            existing["variants"][p] = item["variants"][p]
                            existing["sizeBytes"] += int(item["variants"][p].get("sizeBytes") or 0)

        reachable, ready, external_models = self._probe_health(timeout=0.6)
        if reachable and ready and not self.is_owned_running() and external_models:
            known_ids = {
                f"{m['name']}:{p}"
                for m in models
                for p in (m.get("precisions") or [])
            }
            known_names = {str(m["name"]) for m in models}
            for ext_id in external_models:
                if ext_id in known_ids or ext_id in known_names:
                    continue
                models.append(
                    {
                        "name": ext_id,
                        "sizeBytes": 0,
                        "runtime": "llama.cpp (external)",
                        "type": "llm",
                        "precisions": ["external"],
                        "externalModelId": ext_id,
                        "variants": {
                            "external": {
                                "id": ext_id,
                                "managed": False,
                                "external": True,
                                "source": "external",
                                "missingOnDisk": False,
                            }
                        },
                    }
                )
        return models

    def remove_model(self, target: str, *, allow_whole_model: bool = False) -> dict[str, Any]:
        clean = (target or "").strip()
        if not clean:
            raise ModelActionError("Model target cannot be empty.")
        if clean.endswith(":external"):
            raise ModelActionError("Externally served models cannot be removed from genie_chat_x.")
        if not allow_whole_model:
            if ":" not in clean:
                raise ModelActionError(
                    "Deletion requires an explicit '<model>:<precision>' identifier to avoid removing other variants."
                )
            name_part, prec_part = clean.rsplit(":", 1)
            if not name_part.strip() or not prec_part.strip():
                raise ModelActionError("Invalid '<model>:<precision>' target.")

        if self.is_owned_running() and (
            self._loaded_model == clean or (allow_whole_model and self._loaded_model and self._loaded_model.startswith(f"{clean}:"))
        ):
            self.stop_owned()

        deleted_hf = remove_hf_cached_model(
            clean,
            allow_whole_model=allow_whole_model,
            cache_dir=self.hf_cache_dir,
        )
        unlinked = self.gguf_store.remove_model(clean, allow_whole_model=allow_whole_model)
        if not unlinked and not deleted_hf:
            raise ModelActionError(f"Model '{clean}' was not found in HF cache or linked GGUF catalog.")

        return {
            "removed": clean,
            "deletedFiles": deleted_hf,
            "installed": self.list_installed_models(),
        }

    def supports_vision(self, model: str) -> bool | None:
        entry = self._lookup_entry(model)
        if not entry:
            return None
        mmproj = entry.get("mmprojPath")
        if mmproj and Path(str(mmproj)).is_file():
            return True
        if str(entry.get("type") or "").lower() == "vlm":
            return bool(mmproj and Path(str(mmproj)).is_file())
        return False

    def build_chat_request(
        self,
        *,
        model: str,
        api_messages: list[dict[str, object]],
        enable_think: bool,
        max_tokens: int,
        context_tokens: int | None = None,
        profile: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        disclosures: list[str] = []
        think_cfg = profile.get("think") if isinstance(profile, dict) and isinstance(profile.get("think"), dict) else {}
        think_supported = think_cfg.get("supported")
        if think_supported is False:
            eff_think = False
            include_think_kwarg = False
            if enable_think:
                disclosures.append("Thinking is unsupported for this model per profile; sent without thinking mode.")
        else:
            eff_think = bool(enable_think)
            include_think_kwarg = True

        active_sampling: dict[str, Any] = {}
        raw_sampling = profile.get("sampling") if isinstance(profile, dict) else None
        if isinstance(raw_sampling, dict):
            for k, v in raw_sampling.items():
                if v is not None:
                    active_sampling[k] = v
        if eff_think and isinstance(think_cfg.get("thinkSampling"), dict):
            for k, v in think_cfg["thinkSampling"].items():
                if v is not None:
                    active_sampling[k] = v

        base_payload: dict[str, Any] = {
            "model": model,
            "messages": api_messages,
            "stream": True,
            "max_tokens": max_tokens,
            **active_sampling,
        }
        if tools:
            base_payload["tools"] = tools
        primary_payload = dict(base_payload)
        if include_think_kwarg:
            primary_payload["chat_template_kwargs"] = {"enable_thinking": eff_think}
        primary_payload["stream_options"] = {"include_usage": True}

        fallback_pairs: list[tuple[dict[str, Any], str]] = [
            (base_payload, ""),
        ]
        llama_only = ("top_k", "min_p", "repeat_penalty")
        dropped_ext = [k for k in llama_only if k in base_payload]
        if dropped_ext:
            openai_safe = {k: v for k, v in base_payload.items() if k not in llama_only}
            fallback_pairs.append(
                (
                    openai_safe,
                    "Upstream server rejected extended sampling parameters ("
                    + ", ".join(dropped_ext)
                    + "); retried preserving standard sampling parameters.",
                )
            )

        return {
            "baseUrl": self.base_url,
            "payload": primary_payload,
            "fallbackPayload": base_payload,
            "fallbackPayloads": fallback_pairs,
            "disclosures": disclosures,
        }

    def effective_context_tokens(
        self,
        env_report: dict[str, Any] | None = None,
        *,
        model: str | None = None,
        profile: dict[str, Any] | None = None,
    ) -> int:
        live_ctx = self._probe_live_context()
        if live_ctx is not None:
            return live_ctx
        if self._active_ctx_len:
            return self._active_ctx_len
        if isinstance(profile, dict) and isinstance(profile.get("contextSize"), int) and profile["contextSize"] > 0:
            return int(profile["contextSize"])
        if self.context_override:
            return int(self.context_override)
        rec_ctx = int(((env_report or {}).get("recommendation") or {}).get("recommendedContext") or 4096)
        return rec_ctx

    def default_prompt_char_budget(self, env_report: dict[str, Any] | None = None) -> int:
        return compute_prompt_char_budget(self.effective_context_tokens(env_report))
