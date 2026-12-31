"""GGUF metadata, Hugging Face cache, and linked local-model catalog."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import struct
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from app.api.model_catalog import is_draft_gguf
from app.api.models import ModelActionError, _SPLIT_RE, _detect_quant_tag
from app.environment import app_data_dir, llama_hf_cache_dir, llama_server_command_prefix

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_LOGGER = logging.getLogger(__name__)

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

def _read_gguf_int_array(fh: Any, *, file_size: int | None = None) -> list[int] | None:
    """Read a short array of integers (e.g. per-layer KV heads); skip anything else."""
    hdr = fh.read(12)
    if len(hdr) < 12:
        raise EOFError
    elem_type, count = struct.unpack("<IQ", hdr)
    fmt = {4: "I", 5: "i", 10: "Q", 11: "q"}.get(elem_type)
    if fmt is None or count > 4096:
        if elem_type not in _GGUF_SCALAR_SIZES:
            raise ValueError("Unexpected GGUF array type for head_count_kv")
        byte_len = count * _GGUF_SCALAR_SIZES[elem_type]
        if file_size is not None and fh.tell() + byte_len > file_size:
            raise EOFError
        fh.seek(byte_len, os.SEEK_CUR)
        return None
    raw = fh.read(count * _GGUF_SCALAR_SIZES[elem_type])
    if len(raw) < count * _GGUF_SCALAR_SIZES[elem_type]:
        raise EOFError
    return list(struct.unpack(f"<{count}{fmt}", raw))


_GGUF_META_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}
_GGUF_META_LOCK = threading.Lock()


def read_gguf_metadata(path: str | Path) -> dict[str, Any]:
    """Read basic architecture, block count, KV heads, and context length from a GGUF header."""
    target = Path(path)
    try:
        st = target.stat()
    except OSError:
        return {}
    if not target.is_file():
        return {}
    cache_key = (str(target.resolve()), st.st_mtime_ns, st.st_size)
    with _GGUF_META_LOCK:
        cached = _GGUF_META_CACHE.get(cache_key)
        if cached is not None:
            return dict(cached)
    raw_meta: dict[str, Any] = {}
    try:
        file_size = st.st_size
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
                    is_type_str = key == "general.type"
                    # The model's description comes before the tokenizer tables, which are slow to skip.
                    if key.startswith("tokenizer.") and any(k.endswith(".context_length") for k in raw_meta):
                        break
                    is_target = is_arch_str or is_type_str or key == "general.size_label" or (
                        key.endswith(".block_count")
                        or key.endswith(".nextn_predict_layers")
                        or key.endswith(".attention.head_count_kv")
                        or key.endswith(".attention.head_count")
                        or key.endswith(".embedding_length")
                        or key.endswith(".attention.key_length")
                        or key.endswith(".attention.value_length")
                        or key.endswith(".context_length")
                        or key.endswith(".expert_count")
                        or key.endswith(".pooling_type")
                    )
                    if vtype == 9 and key.endswith(".attention.head_count_kv"):
                        # Hybrid models list KV heads per layer; layers without attention have 0.
                        val = _read_gguf_int_array(fh, file_size=file_size)
                    else:
                        val = _skip_gguf_value(
                            fh,
                            vtype,
                            file_size=file_size,
                            decode_str=is_arch_str or is_type_str or key == "general.size_label",
                        )
                    if val is not None and is_target:
                        raw_meta[key] = val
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
            ("nextn_predict_layers", "draftLayers"),
            ("expert_count", "expertCount"),
        ):
            val = raw_meta.get(f"{arch}.{suffix}")
            if isinstance(val, list) and field == "headCountKv":
                attention = [v for v in val if v > 0]
                if attention:
                    out["headCountKv"] = max(attention)
                    out["globalHeadCountKv"] = min(attention)  # Gemma 4: its full-context layers have fewer
                    out["attentionLayers"] = len(attention)
            elif isinstance(val, int) and val > 0:
                out[field] = val
        width, heads = raw_meta.get(f"{arch}.embedding_length"), raw_meta.get(f"{arch}.attention.head_count")
        if "headDimK" not in out and isinstance(width, int) and isinstance(heads, int) and heads > 0:
            out["headDimK"] = width // heads  # llama.cpp's own default
        pooling_val = raw_meta.get(f"{arch}.pooling_type")
        if isinstance(pooling_val, int):
            out["poolingType"] = pooling_val
    if raw_meta.get("general.type"):
        out["generalType"] = str(raw_meta["general.type"]).strip()
    if raw_meta.get("general.size_label"):
        out["sizeLabel"] = str(raw_meta["general.size_label"])
    with _GGUF_META_LOCK:
        if len(_GGUF_META_CACHE) >= 512:
            _GGUF_META_CACHE.clear()
        _GGUF_META_CACHE[cache_key] = dict(out)
    return out

_NON_CHAT_GGUF_ARCHITECTURES = frozenset({
    "bert",
    "nomic-bert",
    "nomic-bert-moe",
    "jina-bert-v2",
    "roberta",
    "xlm-roberta",
    "neo-bert",
    "modern-bert",
    "eurobert",
    "t5",
    "t5encoder",
    "clip",
    "whisper",
    "wav2vec2",
    "encodec",
    "dac",
})


def is_chat_compatible_gguf_meta(meta: dict[str, Any]) -> bool:
    """Return True only for causal text/vision chat models (excluding embedding, reranker, and audio models)."""
    if not isinstance(meta, dict):
        return True
    if meta.get("poolingType") is not None:
        return False
    general_type = str(meta.get("generalType") or "").strip().lower()
    if general_type and general_type != "model":
        return False
    arch = str(meta.get("architecture") or "").strip().lower()
    if arch in _NON_CHAT_GGUF_ARCHITECTURES:
        return False
    return True


_DRAFT_ARCH_RE = re.compile(r"^(?:dflash.*|eagle3|.*-assistant)$")
_PLAIN_SIZE_RE = re.compile(r"^(\d+(?:\.\d+)?)([BM])$", re.IGNORECASE)


def is_drafter_file(path: Path) -> bool:
    """A drafter by its name, or by what its header shows when the name does not."""
    if is_draft_gguf(path):
        return True
    meta = read_gguf_metadata(path)
    if _DRAFT_ARCH_RE.match(str(meta.get("architecture") or "")):
        return True
    # A drafter can carry its model's own description but holds under one bit per parameter.
    # One part of a split model is small for the same label, so parts are left out.
    size = _PLAIN_SIZE_RE.match(str(meta.get("sizeLabel") or ""))
    if not size or _SPLIT_RE.search(path.name):
        return False
    parameters = float(size.group(1)) * (1e9 if size.group(2).upper() == "B" else 1e6)
    return path.stat().st_size * 8 < parameters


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

def _build_hf_entry(
    repo: str,
    precision: str,
    matched: list[Path],
    chosen_mmproj: Path | None,
    mmproj_size: int,
    repo_dir: Path,
    snap_dir: Path,
) -> dict[str, Any]:
    total_bytes = sum(p.stat().st_size for p in matched) + mmproj_size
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
        "ggufMeta": read_gguf_metadata(matched[0]),
        "repoDir": str(repo_dir),
        "snapshotDir": str(snap_dir),
    }


def _scan_repo_ggufs(repo_dir: Path) -> tuple[Path, list[Path], list[Path]] | None:
    snap_dir = _resolve_snapshot_dir(repo_dir)
    if snap_dir is None:
        return None
    all_ggufs = sorted([p for p in snap_dir.rglob("*.gguf") if p.is_file()], key=lambda p: p.name.lower())
    proj_files = [p for p in all_ggufs if "mmproj" in p.name.lower()]
    main_files = [p for p in all_ggufs if "mmproj" not in p.name.lower() and not is_drafter_file(p)]
    if not main_files:
        return None
    return snap_dir, proj_files, main_files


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

    scanned = _scan_repo_ggufs(repo_dir)
    if scanned is None:
        return None
    snap_dir, proj_files, main_files = scanned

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
    mmproj_size = chosen_mmproj.stat().st_size if chosen_mmproj else 0
    return _build_hf_entry(repo, precision, matched, chosen_mmproj, mmproj_size, repo_dir, snap_dir)


def list_hf_cached_models(
    binary: str | None = None,
    *,
    cache_dir: Path | None = None,
    use_cache_env: bool = False,
) -> list[dict[str, Any]]:
    """List HF-cached GGUF models in a single pass over the Hugging Face cache directory."""
    del binary, use_cache_env
    root = (cache_dir or llama_hf_cache_dir()).expanduser().resolve()
    if not root.is_dir():
        return []

    grouped: dict[str, dict[str, Any]] = {}
    for repo_dir in sorted(root.glob("models--*"), key=lambda p: p.name.lower()):
        if not repo_dir.is_dir():
            continue
        rest = repo_dir.name[len("models--"):]
        if "--" not in rest:
            continue
        owner, repo_name = rest.split("--", 1)
        repo = f"{owner}/{repo_name}"
        scanned = _scan_repo_ggufs(repo_dir)
        if scanned is None:
            continue
        snap_dir, proj_files, main_files = scanned
        chosen_mmproj = min(proj_files, key=lambda p: p.stat().st_size) if proj_files else None
        mmproj_size = chosen_mmproj.stat().st_size if chosen_mmproj else 0

        by_quant: dict[str, list[Path]] = {}
        for p in main_files:
            q = _hf_quant_for_path(p, snap_dir)
            by_quant.setdefault(q, []).append(p)

        for prec, matched in by_quant.items():
            entry = _build_hf_entry(repo, prec, matched, chosen_mmproj, mmproj_size, repo_dir, snap_dir)
            if not is_chat_compatible_gguf_meta(entry.get("ggufMeta") or {}):
                continue
            bucket = grouped.setdefault(
                repo,
                {
                    "name": repo,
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
    reference_scan_failed = False
    unlink_errors: list[OSError] = []

    for raw_f in entry.get("files") or []:
        fp = Path(str(raw_f))
        try:
            if fp.is_symlink():
                try:
                    resolved_blob = fp.resolve()
                except OSError:
                    reference_scan_failed = True
                else:
                    if resolved_blob.is_relative_to(blobs_dir):
                        candidate_blobs.add(resolved_blob)
            fp.unlink(missing_ok=True)
        except OSError as exc:
            unlink_errors.append(exc)

    if unlink_errors:
        raise ModelActionError(
            f"Could not fully remove cached model '{clean}': {unlink_errors[0]}"
        ) from unlink_errors[0]

    remaining_weights = [
        p for p in snap_dir.rglob("*.gguf") if p.is_file() and "mmproj" not in p.name.lower() and not is_drafter_file(p)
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
                    reference_scan_failed = True
        if reference_scan_failed:
            _LOGGER.warning("Skipping cached blob cleanup for %s because a snapshot link could not be resolved", clean)
        else:
            for blob in candidate_blobs - still_referenced:
                try:
                    if blob.is_relative_to(blobs_dir):
                        blob.unlink(missing_ok=True)
                except OSError:
                    _LOGGER.warning("Could not remove unused model cache blob %s", blob, exc_info=True)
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
            main_candidates = [p for p in all_ggufs if "mmproj" not in p.name.lower() and not is_drafter_file(p)]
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
