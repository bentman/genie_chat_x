"""llama.cpp (`llama-server.exe`) runtime adapter, GGUF catalog, and VRAM/RAM offload calculator."""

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
    default_gguf_models_dir,
    inspect_llama_binary,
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


def _read_gguf_str(fh: Any) -> str:
    raw_len = fh.read(8)
    if len(raw_len) < 8:
        raise EOFError
    length = struct.unpack("<Q", raw_len)[0]
    if length > 65_536:
        raise ValueError("GGUF string too long")
    data = fh.read(length)
    if len(data) < length:
        raise EOFError
    return data.decode("utf-8", errors="replace")


def _skip_gguf_value(fh: Any, vtype: int) -> Any:
    if vtype in _GGUF_SCALAR_SIZES:
        size = _GGUF_SCALAR_SIZES[vtype]
        raw = fh.read(size)
        if len(raw) < size:
            raise EOFError
        if vtype in (4, 5, 10, 11):
            fmt = {4: "<I", 5: "<i", 10: "<Q", 11: "<q"}[vtype]
            return struct.unpack(fmt, raw)[0]
        return None
    if vtype == 8:  # string
        return _read_gguf_str(fh)
    if vtype == 9:  # array
        hdr = fh.read(12)
        if len(hdr) < 12:
            raise EOFError
        elem_type, count = struct.unpack("<IQ", hdr)
        if count > 2048:
            # Avoid scanning large tokenizer/merge arrays; stop metadata scan cleanly.
            raise StopIteration
        for _ in range(count):
            _skip_gguf_value(fh, elem_type)
        return None
    raise ValueError(f"Unsupported GGUF value type {vtype}")


def read_gguf_metadata(path: str | Path) -> dict[str, Any]:
    """Read basic architecture, block count, KV heads, and context length from a GGUF header."""
    target = Path(path)
    if not target.is_file():
        return {}
    try:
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

            raw_meta: dict[str, Any] = {}
            for _ in range(min(kv_count, 128)):
                key = _read_gguf_str(fh)
                raw_type = fh.read(4)
                if len(raw_type) < 4:
                    break
                vtype = struct.unpack("<I", raw_type)[0]
                val = _skip_gguf_value(fh, vtype)
                if val is not None and (
                    key == "general.architecture"
                    or key.endswith(".block_count")
                    or key.endswith(".attention.head_count_kv")
                    or key.endswith(".context_length")
                ):
                    raw_meta[key] = val
    except (OSError, EOFError, ValueError, StopIteration, struct.error):
        return {}

    arch = str(raw_meta.get("general.architecture") or "").strip()
    out: dict[str, Any] = {}
    if arch:
        out["architecture"] = arch
        for suffix, field in (
            ("block_count", "blockCount"),
            ("attention.head_count_kv", "headCountKv"),
            ("context_length", "contextLength"),
        ):
            val = raw_meta.get(f"{arch}.{suffix}")
            if isinstance(val, int) and val > 0:
                out[field] = val
    return out


class GgufModelStore:
    """Thread-safe atomic JSON catalog for managed and linked local GGUF models."""

    def __init__(
        self,
        *,
        catalog_path: Path | None = None,
        managed_dir: Path | None = None,
    ) -> None:
        self.catalog_path = catalog_path or (app_data_dir() / "gguf_models.json")
        self.managed_dir = managed_dir or default_gguf_models_dir()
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

    def register_managed(
        self,
        *,
        name: str,
        precision: str,
        files: list[Path],
        mmproj_path: Path | None = None,
        model_type: str = "llm",
    ) -> dict[str, Any]:
        if not files:
            raise ModelActionError("Cannot register managed GGUF model with no files.")
        resolved_files = [str(Path(f).resolve()) for f in files]
        total_size = sum(Path(f).stat().st_size for f in resolved_files if Path(f).is_file())
        if mmproj_path and Path(mmproj_path).is_file():
            total_size += Path(mmproj_path).stat().st_size
        meta = read_gguf_metadata(resolved_files[0])
        entry = {
            "id": f"{name}:{precision}",
            "name": name,
            "precision": precision,
            "type": model_type,
            "runtime": "llama.cpp",
            "entryPath": resolved_files[0],
            "files": resolved_files,
            "mmprojPath": str(Path(mmproj_path).resolve()) if mmproj_path else None,
            "sizeBytes": total_size,
            "managed": True,
            "ggufMeta": meta,
            "createdAt": time.time(),
        }
        return self._upsert(entry)

    def register_local(
        self,
        *,
        name: str,
        local_path: str,
        copy_to_managed: bool = False,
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

        if copy_to_managed:
            total_bytes = sum(p.stat().st_size for p in weight_files) + (
                mmproj_file.stat().st_size if mmproj_file else 0
            )
            self.managed_dir.mkdir(parents=True, exist_ok=True)
            free_bytes = get_disk_info(self.managed_dir)["freeBytes"]
            if total_bytes + (128 * 1024 * 1024) >= free_bytes:
                raise ModelActionError("Not enough free disk space to copy GGUF files into managed cache.")
            safe_slug = re.sub(r"[^A-Za-z0-9._-]+", "__", slug)
            safe_prec = re.sub(r"[^A-Za-z0-9._-]+", "_", precision)
            dest_dir = (self.managed_dir.resolve() / safe_slug / safe_prec).resolve()
            if not dest_dir.is_relative_to(self.managed_dir.resolve()):
                raise ModelActionError("Invalid managed destination path.")
            dest_dir.mkdir(parents=True, exist_ok=True)
            copied: list[Path] = []
            for p in weight_files:
                dst = dest_dir / p.name
                shutil.copy2(p, dst)
                copied.append(dst)
            copied_mmproj = None
            if mmproj_file:
                copied_mmproj = dest_dir / mmproj_file.name
                shutil.copy2(mmproj_file, copied_mmproj)
            return self.register_managed(
                name=slug,
                precision=precision,
                files=copied,
                mmproj_path=copied_mmproj,
                model_type=mtype,
            )

        # Default: link-in-place (zero disk copy; removing never touches user files).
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
            is_managed = bool(item.get("managed", False))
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
                "managed": is_managed,
                "source": "managed" if is_managed else "linked",
                "missingOnDisk": not exists,
                "entryPath": str(entry_path),
                "sizeBytes": int(item.get("sizeBytes") or 0),
                "ggufMeta": item.get("ggufMeta") or {},
            }
        return list(grouped.values())

    def remove_model(self, target: str, *, allow_whole_model: bool = False) -> dict[str, Any]:
        clean = (target or "").strip()
        if not clean:
            raise ModelActionError("Model target cannot be empty.")
        if not allow_whole_model:
            if ":" not in clean:
                raise ModelActionError(
                    "Deletion requires an explicit '<model>:<precision>' identifier to avoid removing other variants."
                )
            name_part, prec_part = clean.rsplit(":", 1)
            if not name_part.strip() or not prec_part.strip():
                raise ModelActionError("Invalid '<model>:<precision>' target.")

        managed_root = self.managed_dir.resolve()
        removed_entries: list[dict[str, Any]] = []
        with self._lock:
            entries = self._read_unlocked()
            kept: list[dict[str, Any]] = []
            for item in entries:
                match = (item.get("id") == clean) if not allow_whole_model else (
                    item.get("id") == clean or item.get("name") == clean
                )
                if match:
                    removed_entries.append(item)
                else:
                    kept.append(item)
            if not removed_entries:
                raise ModelActionError(f"Model '{clean}' was not found in GGUF catalog.")
            self._write_unlocked(kept)

        deleted_files = False
        for item in removed_entries:
            # Linked local models NEVER delete source files on disk.
            if not bool(item.get("managed", False)):
                continue
            paths_to_check = list(item.get("files") or [])
            if item.get("mmprojPath"):
                paths_to_check.append(item["mmprojPath"])
            for raw_p in paths_to_check:
                try:
                    p = Path(str(raw_p)).resolve()
                    if p.is_relative_to(managed_root) and p.is_file():
                        p.unlink(missing_ok=True)
                        deleted_files = True
                        parent = p.parent
                        if parent != managed_root and parent.is_relative_to(managed_root):
                            try:
                                parent.rmdir()
                            except OSError:
                                pass
                except OSError:
                    continue

        return {
            "removed": clean,
            "deletedFiles": deleted_files,
            "installed": self.list_installed_models(),
        }


class LlamaCppAdapter(RuntimeAdapter):
    """Runtime adapter for Windows x64 llama-server.exe in CUDA or CPU mode."""

    def __init__(
        self,
        *,
        mode: str,
        gguf_store: GgufModelStore,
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
        self.base_url = validate_loopback_base_url(base_url, f"{self.runtime_id} URL")
        self.binary_path = binary_path
        self.context_override = context_override

        self._lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self._stderr_tail: deque[str] = deque(maxlen=40)
        self._loaded_model: str | None = None
        self._active_ctx_len: int | None = None
        self._load_state: str = "idle"
        self._last_error: str | None = None
        self._supports_reasoning_flag: bool | None = None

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
        return None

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
        """Query llama-server /props for the actual allocated KV-cache n_ctx."""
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
            "disk": get_disk_info(self.gguf_store.managed_dir),
            "capabilities": self.capabilities().to_dict(),
        }

    def _supports_reasoning_format(self, binary: str) -> bool:
        if self._supports_reasoning_flag is not None:
            return self._supports_reasoning_flag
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
            self._supports_reasoning_flag = "--reasoning-format" in (proc.stdout or "")
        except (OSError, subprocess.SubprocessError):
            self._supports_reasoning_flag = False
        return self._supports_reasoning_flag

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
    ) -> list[str]:
        cmd = [
            *llama_server_command_prefix(binary),
            "-m",
            str(entry["entryPath"]),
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
        mmproj = entry.get("mmprojPath")
        if mmproj and Path(str(mmproj)).is_file():
            cmd.extend(["--mmproj", str(mmproj)])
        if self._supports_reasoning_format(binary):
            cmd.extend(["--reasoning-format", "auto"])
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
    ) -> tuple[int, int, int]:
        """Compute (ctx_len, gpu_layers, threads) from hardware and GGUF size/metadata."""
        mem = (env_report or {}).get("memory") or get_memory_info()
        gpus = (env_report or {}).get("gpus") or []
        nv_gpu = next((g for g in gpus if isinstance(g, dict) and g.get("vendor") == "nvidia"), None)
        rec = (env_report or {}).get("recommendation") or {}
        default_ctx = int(self.context_override or rec.get("recommendedContext") or 4096)
        meta = entry.get("ggufMeta") or {}
        if isinstance(meta.get("contextLength"), int) and meta["contextLength"] > 0:
            default_ctx = min(default_ctx, int(meta["contextLength"]))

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
        )

        ctx_len = int(self.context_override or fit.get("recommendedContext") or default_ctx)
        gpu_layers = 0 if self.mode == "cpu" else int(fit.get("recommendedGpuLayers") or 0)
        cpu_info = (env_report or {}).get("cpu") or {}
        physical = cpu_info.get("physicalCores")
        logical = int(cpu_info.get("logicalCores") or os.cpu_count() or 4)
        threads = int(physical) if isinstance(physical, int) and physical > 0 else max(2, min(16, logical // 2 or 2))
        return ctx_len, gpu_layers, threads

    def _format_launch_error(self, code: int | None) -> str:
        tail = " | ".join(list(self._stderr_tail)[-8:])
        lower = tail.lower()
        if "out of memory" in lower or "cudaerrormemoryallocation" in lower or "failed to allocate" in lower:
            return (
                "Insufficient GPU VRAM or system memory to load this model at the configured context/offload. "
                f"Try a smaller quant (e.g., Q4_K_M / Q4_K_S) or CPU mode. ({tail})"
            )
        if "cuda" in lower and ("driver" in lower or "no kernel image" in lower or "not supported" in lower):
            return f"CUDA runtime/driver incompatibility starting llama-server: {tail}"
        return tail or f"llama-server exited early with code {code}"

    def ensure_started(
        self,
        *,
        app_origin: str | None = None,
        model: str | None = None,
        env_report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        reachable, ready, external_models = self._probe_health()
        if reachable and not self.is_owned_running():
            # External llama-server already running — never interrupt or replace it.
            return self.get_status(env_report)

        if not model:
            installed = self.gguf_store.list_installed_models()
            if installed:
                first = installed[0]
                precs = first.get("precisions") or []
                if precs:
                    model = f"{first['name']}:{precs[0]}"
        if not model:
            raise RuntimeError("Select or download a GGUF model first before starting llama-server.")

        self.prepare_model(model, env_report=env_report)
        return self.get_status(env_report)

    def prepare_model(
        self,
        model: str,
        *,
        env_report: dict[str, Any] | None = None,
        wait_seconds: float = 60.0,
    ) -> dict[str, Any]:
        """Ensure the requested GGUF model is loaded in owned llama-server (or served externally)."""
        reachable, ready, external_models = self._probe_health()
        if reachable and not self.is_owned_running():
            if not ready:
                raise RuntimeError("External llama-server is currently loading a model; please wait and retry.")
            return {
                "ready": True,
                "model": external_models[0] if external_models else model,
                "externalServer": True,
                "switched": False,
            }

        if self.is_owned_running() and self._loaded_model == model and ready:
            return {"ready": True, "model": model, "switched": False}

        entry = self.gguf_store.get_entry(model)
        if not entry:
            raise ModelActionError(f"Model '{model}' is not registered in the GGUF catalog.")
        entry_path = Path(str(entry.get("entryPath") or ""))
        if not entry_path.is_file():
            raise ModelActionError(f"Model file missing on disk: {entry_path}")

        binary = self._resolve_binary(env_report)
        if not binary:
            rt_reason = ((env_report or {}).get("runtimes") or {}).get(self.runtime_id, {}).get("reason")
            raise FileNotFoundError(rt_reason or f"Compatible llama.exe / llama-server.exe for {self.runtime_id} was not found.")

        self.stop_owned()

        parsed = urllib.parse.urlsplit(self.base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 18182
        ctx_len, gpu_layers, threads = self._compute_launch_params(entry, env_report)

        cmd = self._build_launch_command(
            binary=binary,
            entry=entry,
            host=host,
            port=port,
            ctx_len=ctx_len,
            gpu_layers=gpu_layers,
            threads=threads,
            model=model,
        )

        self._stderr_tail.clear()
        self._last_error = None
        self._load_state = "loading"

        sub_env = build_cuda_subprocess_env((env_report or {}).get("cudaToolkit")) if self.mode == "cuda" else None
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
                self._load_state = "ready"
                return {
                    "ready": True,
                    "model": model,
                    "switched": True,
                    "contextLength": ctx_len,
                    "gpuLayers": gpu_layers,
                }
            if proc.poll() is not None:
                err = self._format_launch_error(proc.returncode)
                self._load_state = "error"
                self._last_error = err
                self.stop_owned()
                raise RuntimeError(err)
            time.sleep(0.35)

        self._load_state = "error"
        self._last_error = "Timed out waiting for llama-server to finish loading the model."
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
        if self._load_state != "error":
            self._load_state = "idle"
        return {"stopped": True}

    def list_installed_models(self) -> list[dict[str, Any]]:
        models = self.gguf_store.list_installed_models()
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
        if target.endswith(":external"):
            raise ModelActionError("Externally served models cannot be removed from genie_chat_x.")
        if self.is_owned_running() and (
            self._loaded_model == target or (allow_whole_model and self._loaded_model and self._loaded_model.startswith(f"{target}:"))
        ):
            self.stop_owned()
        return self.gguf_store.remove_model(target, allow_whole_model=allow_whole_model)

    def supports_vision(self, model: str) -> bool | None:
        entry = self.gguf_store.get_entry(model)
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
    ) -> dict[str, Any]:
        base_payload: dict[str, Any] = {
            "model": model,
            "messages": api_messages,
            "stream": True,
            "max_tokens": max_tokens,
        }
        primary_payload = dict(base_payload)
        primary_payload["chat_template_kwargs"] = {"enable_thinking": bool(enable_think)}
        primary_payload["stream_options"] = {"include_usage": True}
        return {
            "baseUrl": self.base_url,
            "payload": primary_payload,
            "fallbackPayload": base_payload,
        }

    def effective_context_tokens(
        self,
        env_report: dict[str, Any] | None = None,
        *,
        model: str | None = None,
    ) -> int:
        live_ctx = self._probe_live_context()
        if live_ctx is not None:
            return live_ctx
        if self._active_ctx_len:
            return self._active_ctx_len
        if self.context_override:
            return int(self.context_override)
        rec_ctx = int(((env_report or {}).get("recommendation") or {}).get("recommendedContext") or 4096)
        return rec_ctx

    def default_prompt_char_budget(self, env_report: dict[str, Any] | None = None) -> int:
        return compute_prompt_char_budget(self.effective_context_tokens(env_report))
