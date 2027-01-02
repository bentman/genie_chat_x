"""llama.cpp runtime adapter for model serving and download lifecycle."""

from __future__ import annotations

import http.client
import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from pathlib import Path
from typing import Any

from app.api import drafters
from app.api.chat import compute_prompt_char_budget
from app.api.geniex import get_disk_info, get_memory_info
from app.api.models import (
    ModelActionError,
    estimate_llama_fit,
)
from app.api.model_catalog import (
    _FIT_PRINT_RE,
    KV_BYTES,
    MOE_SPLIT_CONTEXT,
    chat_context_for_memory,
    gpu_chat_context,
    gpu_reserve_bytes,
    largest_fitting_context,
    split_context,
    usable_gpu_bytes,
)
from app.environment import (
    _probe_nvidia_smi,
    build_cuda_subprocess_env,
    find_llama_binary,
    inspect_llama_binary,
    is_standalone_llama_server,
    llama_hf_cache_dir,
    llama_server_command_prefix,
)
from app.runtimes.base import RuntimeAdapter, RuntimeCapabilities, validate_loopback_base_url
from app.runtimes.profiles import LLAMA_SERVER_KEYS, RISKY_OPTIONS, parse_extra_options
from app.runtimes.llamacpp_store import (
    GgufModelStore,
    inspect_hf_cache_entry,
    list_hf_cached_models,
    parse_llama_cache_list,
    read_gguf_metadata,
    remove_hf_cached_model,
)

DEFAULT_LLAMA_HOST = os.environ.get("LLAMA_SERVER_HOST", "127.0.0.1:18182")
DEFAULT_LLAMA_BASE_URL = f"http://{DEFAULT_LLAMA_HOST}"
_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
# The model's name on the app's own server. A section named after the model would be rewritten
# by llama (UD-Q4_K_S is listed as Q4_K_S), and it refuses such a name as an alias.
_PRESET_SECTION = "genie-chat-x"
DRAFTER_MIN_CONTEXT = 8192
# First llama.cpp build whose fit measures every kind of drafter with the model (ggml-org/llama.cpp PR 35189).
_DRAFTER_FIT_BUILD = 13608


def moe_cache_budget_mib(gpu_bytes: int, gpu_total_bytes: int, *, extra_gpu_bytes: int = 0) -> int:
    """GPU expert-cache size in MiB that leaves room for OS, driver, and compute spikes."""
    usable = max(0, gpu_total_bytes - 2 * 1024**3 - extra_gpu_bytes)
    headroom_mib = max(0, (usable - gpu_bytes) // 1024**2)
    if headroom_mib >= 512:
        return max(256, headroom_mib // 2)
    return headroom_mib // 2


def _profile_options(profile: dict[str, Any] | None) -> dict[str, Any]:
    """Preset entries for the server settings and extra options saved in a profile."""
    llama_cfg = profile.get("llama") if isinstance(profile, dict) and isinstance(profile.get("llama"), dict) else {}
    options: dict[str, Any] = {
        option: llama_cfg[key] for key, (option, *_) in LLAMA_SERVER_KEYS.items() if llama_cfg.get(key) is not None
    }
    if "parallel" in options:
        # One shared pool, so asking for more replies at once does not divide the conversation length.
        options["kv-unified"] = "true"
    options.update(parse_extra_options(llama_cfg.get("extraOptions") or ""))
    return options


def _cuts_preset_value(text: str) -> bool:
    return " #" in text or " ;" in text


_OPENCL_INIT_RE = re.compile(r"ggml_opencl|GPUOpenCL|Adreno", re.IGNORECASE)
_MOE_CACHE_PICKED_RE = re.compile(r"same as: .*--moe-cache-mib (\d+)")
_OFFLOAD_LAYERS_RE = re.compile(r"offloaded\s+(\d+)/(\d+)\s+layers\s+to\s+GPU", re.IGNORECASE)


class LlamaCppAdapter(RuntimeAdapter):
    """Runtime adapter for llama.exe (`llama serve`) and standalone `llama-server.exe` across CUDA, OpenCL, and CPU."""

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
        if mode not in {"cuda", "opencl", "cpu"}:
            raise ValueError(f"Unsupported LlamaCppAdapter mode: {mode}")
        self.mode = mode
        self.backend = mode
        self.runtime_id = f"llama-{mode}"
        self.display_name = {
            "cuda": "nVidia-GPU (llama.cpp)",
            "opencl": "Adreno-GPU (llama.cpp)",
            "cpu": "CPU (llama.cpp)",
        }[mode]
        self.gguf_store = gguf_store
        self._custom_hf_cache_dir = hf_cache_dir
        self.base_url = validate_loopback_base_url(base_url, f"{self.runtime_id} URL")
        self.binary_path = binary_path
        self.context_override = context_override

        self._lock = threading.Lock()
        self._process: subprocess.Popen[bytes] | None = None
        self._stderr_tail: deque[str] = deque(maxlen=200)
        self._loaded_model: str | None = None
        self._active_ctx_len: int | None = None
        self._loaded_launch_signature: tuple[Any, ...] | None = None
        # Launch parameters of the loaded model, reused while it stays loaded: measuring free memory
        # again with the model in it would shrink the context and force a reload.
        self._loaded_params_key: tuple[Any, ...] | None = None
        self._loaded_params: tuple[int, int | None, int, list[str]] | None = None
        self._load_state: str = "idle"
        self._last_error: str | None = None
        self._supports_reasoning_flag: bool | None = None
        self._supports_reasoning_budget: bool | None = None
        self._supports_flash_attn: bool | None = None
        self._supports_kv_type_k: bool | None = None
        self._supports_kv_type_v: bool | None = None
        self._supports_no_kv_offload: bool | None = None
        self._supports_moe_cache_fit: bool | None = None
        self._supports_cpu_moe: bool | None = None
        self._supports_n_cpu_moe: bool | None = None
        self._supports_moe_cache_mib: bool | None = None
        self._help_text = ""
        self._fits_drafter: bool | None = None
        self._loaded_drafter: str | None = None
        self._loaded_moe_split: bool = False
        self._loaded_moe_cache_mib: int = 0
        self._last_launch_moe_split: bool = False
        self._last_launch_moe_cache_mib: int = 0
        self._drafter_note: str | None = None
        self._crowded_by_drafter: set[tuple[str, str]] = set()  # models and drafters that left too little context
        self._loaded_device_detail: str | None = None
        self._startup_device_note: str | None = None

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
            supportsGpuOffload=self.mode in {"cuda", "opencl"},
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

    def _http_get_json(self, path: str, timeout: float) -> tuple[int, Any] | None:
        parsed = urllib.parse.urlparse(self.base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        prefix = parsed.path.rstrip("/")
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
        try:
            conn.request("GET", f"{prefix}{path}", headers={"Accept": "application/json"})
            resp = conn.getresponse()
            raw = resp.read()
            payload = json.loads(raw.decode("utf-8")) if raw else None
            return resp.status, payload
        except (http.client.HTTPException, OSError, TimeoutError, json.JSONDecodeError, ValueError):
            return None
        finally:
            conn.close()

    def _probe_health(self, timeout: float = 1.2) -> tuple[bool, bool, list[str]]:
        """Return (reachable, ready_200, model_ids)."""
        parsed = urllib.parse.urlparse(self.base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        prefix = parsed.path.rstrip("/")
        conn = http.client.HTTPConnection(host, port, timeout=timeout)
        try:
            conn.request("GET", f"{prefix}/health", headers={"Accept": "application/json"})
            resp = conn.getresponse()
            resp.read()
            reachable = True
            ready = resp.status == 200
        except (http.client.HTTPException, OSError, TimeoutError, ValueError):
            conn.close()
            return False, False, []

        models: list[str] = []
        try:
            conn.request("GET", f"{prefix}/v1/models", headers={"Accept": "application/json"})
            resp_m = conn.getresponse()
            raw_m = resp_m.read()
            if resp_m.status == 200 and raw_m:
                payload = json.loads(raw_m.decode("utf-8"))
                models = [
                    str(item["id"])
                    for item in payload.get("data", [])
                    if isinstance(item, dict) and item.get("id")
                    # A server that lists every downloaded model says which of them are loaded.
                    and (not isinstance(item.get("status"), dict) or item["status"].get("value") in ("loaded", "sleeping"))
                ]
        except (http.client.HTTPException, OSError, TimeoutError, json.JSONDecodeError, ValueError):
            pass
        finally:
            conn.close()
        return reachable, ready, models

    def _model_state(self, timeout: float = 1.0) -> tuple[str, bool]:
        """(status, failed) of the model on the app's own server, which answers before the model has loaded."""
        res = self._http_get_json("/v1/models", timeout=timeout)
        data = res[1].get("data") if res and isinstance(res[1], dict) else None
        for item in data if isinstance(data, list) else []:
            if isinstance(item, dict) and item.get("id") == _PRESET_SECTION and isinstance(item.get("status"), dict):
                return str(item["status"].get("value") or ""), bool(item["status"].get("failed"))
        return "", False

    def _probe_live_context(self, timeout: float = 0.6) -> int | None:
        """Query `llama serve` /props for the actual allocated KV-cache n_ctx."""
        # The app's own server needs the model named; a server started by someone else may not.
        query = f"?model={_PRESET_SECTION}" if self.is_owned_running() else ""
        res = self._http_get_json(f"/props{query}", timeout=timeout)
        if res is None:
            return None
        status, payload = res
        if status != 200 or not isinstance(payload, dict):
            return None
        gen = payload.get("default_generation_settings")
        raw_ctx = gen.get("n_ctx") if isinstance(gen, dict) else payload.get("n_ctx")
        try:
            n_ctx = int(raw_ctx)
        except (TypeError, ValueError):
            return None
        return n_ctx if 512 <= n_ctx <= 16_777_216 else None  # models now reach 1M+ tokens

    def is_owned_running(self) -> bool:
        with self._lock:
            return self._process is not None and self._process.poll() is None

    def get_status(self, env_report: dict[str, Any] | None = None) -> dict[str, Any]:
        rt_env = ((env_report or {}).get("runtimes") or {}).get(self.runtime_id) or {}
        rt_status = str(rt_env.get("status") or ("detected" if self._resolve_binary(env_report) else "missing"))
        reachable, ready, external_models = self._probe_health()
        owned = self.is_owned_running()
        external = bool(reachable and not owned)
        if owned:
            ready = reachable and self._load_state == "ready"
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
            "loadedDevice": (
                self._loaded_device_detail
                or ("CUDA" if self.mode == "cuda" else ("OpenCL" if self.mode == "opencl" else "CPU"))
            ) if (reachable and ready) else None,
            "loadedDrafter": self._loaded_drafter if ready else None,
            "moeSplit": bool(self._loaded_moe_split and ready),
            "moeCacheMib": int(self._loaded_moe_cache_mib or 0) if ready else 0,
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
        self._help_text = help_text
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
        if self._supports_no_kv_offload is None:
            self._supports_no_kv_offload = "--no-kv-offload" in help_text
        if self._supports_moe_cache_fit is None:
            self._supports_moe_cache_fit = "--moe-cache-fit" in help_text
        if self._supports_cpu_moe is None:
            self._supports_cpu_moe = "--cpu-moe" in help_text
        if self._supports_n_cpu_moe is None:
            self._supports_n_cpu_moe = "--n-cpu-moe" in help_text
        if self._supports_moe_cache_mib is None:
            self._supports_moe_cache_mib = "--moe-cache-mib" in help_text

    def _llama_fits_drafter(self, binary: str) -> bool:
        """True when this llama.cpp counts the drafter itself while fitting a model to the GPU."""
        if self._fits_drafter is None:
            try:
                proc = subprocess.run(
                    [*llama_server_command_prefix(binary), "--version"],
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=4,
                    stdin=subprocess.DEVNULL,
                    creationflags=_CREATE_NO_WINDOW,
                    check=False,
                )
            except (OSError, subprocess.SubprocessError):
                return False
            build = re.search(r"\bbuild (\d+)", f"{proc.stdout or ''}\n{proc.stderr or ''}")
            self._fits_drafter = bool(build and int(build.group(1)) >= _DRAFTER_FIT_BUILD)
        return self._fits_drafter

    def _llama_sizes_moe(self, binary: str, moe_cache_fit: bool, drafter: dict[str, Any] | None) -> bool:
        """True when llama itself splits a mixture-of-experts model and sizes its GPU expert cache."""
        return moe_cache_fit and (not drafter or self._llama_fits_drafter(binary))

    def memory_without_model(self, env_report: dict[str, Any] | None = None) -> dict[str, int]:
        # refresh_free_memory reads it just before each load.
        before_load = (env_report or {}).get("memory") if self.is_owned_running() else None
        return before_load or get_memory_info()

    def refresh_free_memory(self, env_report: dict[str, Any] | None, *, settle: bool = False) -> None:
        """Update the report's free RAM and GPU memory; settle waits for a model that just stopped to release its own."""
        if not env_report:
            return
        gpus = [g for g in env_report.get("gpus") or [] if isinstance(g, dict) and g.get("vendor") == "nvidia"]

        def read() -> tuple[dict[str, int], dict[int, int | None]]:
            return get_memory_info(), {g["index"]: g["freeVramBytes"] for g in _probe_nvidia_smi()[0]} if gpus else {}

        memory, vram = read()
        deadline = time.monotonic() + 3.0
        while settle and time.monotonic() < deadline:
            time.sleep(0.25)
            before, (memory, vram) = (memory, vram), read()
            grown = [memory["availBytes"] - before[0]["availBytes"]]
            grown += [(free or 0) - (before[1].get(index) or 0) for index, free in vram.items()]
            settle = max(grown) > 64 * 1024**2
        env_report["memory"] = memory
        for position, gpu in enumerate(gpus):
            free = vram.get(gpu.get("index", position))
            if free is not None:
                gpu["freeVramBytes"] = free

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
                if self._supports_reasoning_budget and isinstance(prof_budget, int):
                    # Thinking is unrestricted (llama.cpp's default) unless the profile sets a budget.
                    reasoning_budget_eff = int(prof_budget)
                    extra.extend(["--reasoning-budget", str(reasoning_budget_eff)])
                elif isinstance(prof_budget, int):
                    disclosures.append(
                        f"Installed llama.exe does not support --reasoning-budget; custom budget ({prof_budget}) was not applied."
                    )
        elif isinstance(prof_budget, int):
            disclosures.append(
                f"Installed llama.exe does not support --reasoning-budget; custom budget ({prof_budget}) was not applied."
            )

        reasoning_effort = think_cfg.get("reasoningEffort")
        if reasoning_effort:
            if think_supported is False:
                disclosures.append(f"reasoningEffort ({reasoning_effort}) ignored because Think is unsupported for this model.")
                reasoning_effort = None
            elif "--reasoning-effort" in self._help_text:
                extra.extend(["--reasoning-effort", str(reasoning_effort)])
            else:
                disclosures.append(
                    f"Installed llama.exe does not support --reasoning-effort; reasoning effort ({reasoning_effort}) was not applied."
                )
                reasoning_effort = None

        flash_cfg = llama_cfg.get("flashAttn")
        kv_k_cfg = llama_cfg.get("kvCacheTypeK")
        kv_v_cfg = llama_cfg.get("kvCacheTypeV")
        flash_eff: str | None = None
        kv_k_eff: str | None = None
        kv_v_eff: str | None = None

        kv_v_to_apply = kv_v_cfg if kv_v_cfg in KV_BYTES else None
        if kv_v_to_apply not in (None, "f16") and flash_cfg == "off":
            disclosures.append(
                f"KV cache V quantization ({kv_v_to_apply}) requires Flash Attention; skipped because flashAttn is 'off'."
            )
            kv_v_to_apply = None

        if kv_v_to_apply not in (None, "f16") and flash_cfg in (None, "auto"):
            if self._supports_flash_attn:
                flash_to_apply: str | None = "on"
            else:
                disclosures.append(
                    f"Installed llama.exe does not support --flash-attn; skipped kvCacheTypeV='{kv_v_to_apply}'."
                )
                flash_to_apply = None
                kv_v_to_apply = None
        else:
            flash_to_apply = flash_cfg if flash_cfg in ("on", "off") else None

        if flash_to_apply:
            if self._supports_flash_attn:
                extra.extend(["--flash-attn", flash_to_apply])
                flash_eff = flash_to_apply
            else:
                disclosures.append(
                    f"Installed llama.exe does not support --flash-attn; flashAttn='{flash_to_apply}' was not applied."
                )

        if kv_k_cfg in KV_BYTES:
            if self._supports_kv_type_k:
                extra.extend(["--cache-type-k", str(kv_k_cfg)])
                kv_k_eff = str(kv_k_cfg)
            else:
                disclosures.append(
                    f"Installed llama.exe does not support --cache-type-k; kvCacheTypeK='{kv_k_cfg}' was not applied."
                )

        if kv_v_to_apply:
            if self._supports_kv_type_v:
                extra.extend(["--cache-type-v", str(kv_v_to_apply)])
                kv_v_eff = str(kv_v_to_apply)
            else:
                disclosures.append(
                    f"Installed llama.exe does not support --cache-type-v; kvCacheTypeV='{kv_v_to_apply}' was not applied."
                )

        no_kvo_eff = False
        if llama_cfg.get("noKvOffload") is True:
            if self._supports_no_kv_offload:
                extra.append("--no-kv-offload")
                no_kvo_eff = True
            else:
                disclosures.append("Installed llama.exe does not support --no-kv-offload; KV cache remains on GPU.")

        sig_part = (reasoning_fmt_eff, reasoning_budget_eff, reasoning_effort, flash_eff, kv_k_eff, kv_v_eff, no_kvo_eff)
        return extra, sig_part, disclosures

    def _llama_process_env(self, binary: str, env_report: dict[str, Any] | None) -> tuple[dict[str, str] | None, str | None]:
        """Environment and working folder for llama.exe (CUDA paths, custom model cache)."""
        sub_env = build_cuda_subprocess_env((env_report or {}).get("cudaToolkit")) if self.mode == "cuda" else None
        if self._custom_hf_cache_dir is not None:
            sub_env = dict(sub_env or os.environ)
            sub_env["LLAMA_CACHE"] = str(self._custom_hf_cache_dir.resolve())
        bin_parent = Path(binary).parent
        return sub_env, None if "windowsapps" in str(bin_parent).lower() else str(bin_parent)

    @staticmethod
    def _flags_context(entry: dict[str, Any], ctx_len: int) -> int:
        """Context to size other flags by; when llama serve picks it (0), assume the model's own."""
        model_ctx = (entry.get("ggufMeta") or {}).get("contextLength")
        return ctx_len or (int(model_ctx) if isinstance(model_ctx, int) and model_ctx > 0 else 32768)

    def _build_launch_command(
        self,
        *,
        binary: str,
        entry: dict[str, Any],
        host: str,
        port: int,
        ctx_len: int,
        gpu_layers: int | str | None,
        threads: int,
        model: str,
        profile: dict[str, Any] | None = None,
        moe_cache_fit: bool = False,
        drafter: dict[str, Any] | None = None,
        gpu_total_bytes: int = 0,
        fit_ctx: int | None = None,
        moe_cache_mib: int | None = None,
        opencl_device: str | None = None,
    ) -> tuple[list[str], str, str | None]:
        """Return (command, preset file text, folder the preset's file names are relative to).

        `llama serve` given a model on its command line may hand it to a shared background
        service that outlives the app. A preset file keeps the server a process the app owns.
        """
        folder: str | None = None
        options: dict[str, Any] = {}
        llama_cfg = profile.get("llama") if isinstance(profile, dict) and isinstance(profile.get("llama"), dict) else {}
        explicit_n_cpu_moe = llama_cfg.get("nCpuMoe")
        explicit_cpu_moe = llama_cfg.get("moeMode") == "cpu_experts" and explicit_n_cpu_moe is None
        explicit_moe = explicit_cpu_moe or explicit_n_cpu_moe is not None
        explicit_cache_mib = llama_cfg.get("moeCacheMib")
        if entry.get("source") == "hf_cache":
            options["hf-repo"] = model
        else:
            files = {"model": Path(str(entry["entryPath"]))}
            mmproj = entry.get("mmprojPath")
            if mmproj and Path(str(mmproj)).is_file():
                files["mmproj"] = Path(str(mmproj))
            # A preset value ends at " #" or " ;". Folder names with those are left out of the file.
            if any(_cuts_preset_value(path.as_posix()) for path in files.values()):
                folder = str(files["model"].parent)
                if any(_cuts_preset_value(path.name) or str(path.parent) != folder for path in files.values()):
                    raise ModelActionError("Rename the model file or its folder to remove ' #' and ' ;', then try again.")
                options.update({key: path.name for key, path in files.items()})
            else:
                options.update({key: path.as_posix() for key, path in files.items()})
        # Left unset, llama serve uses the model's own context and fits it and the GPU layers to free memory.
        if ctx_len:
            options["ctx-size"] = ctx_len
        if gpu_layers is not None and self.mode != "opencl":
            options["gpu-layers"] = gpu_layers
        options["threads"] = threads
        reserve_mib = gpu_reserve_bytes(gpu_total_bytes) // 1024**2
        if self.mode == "cuda" and reserve_mib < 1024:
            options["fit-target"] = reserve_mib  # llama's default 1 GiB would push layers off a small GPU
        if explicit_cpu_moe:
            options["cpu-moe"] = "true"
        elif not explicit_moe and self._llama_sizes_moe(binary, moe_cache_fit, drafter):
            options["moe-cache-fit"] = "true"
            if not ctx_len:
                # moe-cache-fit gives up when the model's whole context does not fit, which leaves llama's 4K minimum.
                options["ctx-size"] = self._moe_split_context(binary, entry, llama_cfg, reserve_mib, drafter)
        if drafter:
            options["spec-type"] = drafter["specType"]
            options["spec-draft-n-max"] = drafter["draftMax"]
            if drafter["path"]:
                options["spec-draft-model"] = Path(drafter["path"]).as_posix()
                options["spec-draft-ngl"] = "all" if (self.mode in {"cuda", "opencl"} and gpu_layers != 0) else 0
            # Keep llama from shrinking the conversation below what fits on GPU beside the drafter.
            if not ctx_len and "ctx-size" not in options:
                target_fit_ctx = min(32768, self._flags_context(entry, 0)) if fit_ctx is None else fit_ctx
                if target_fit_ctx > 0:
                    options["fit-ctx"] = target_fit_ctx
            if self.mode == "cuda" and not self._llama_fits_drafter(binary):
                # Older builds do not count every drafter when they fit a model: set its memory aside.
                options["fit-target"] = reserve_mib + drafter["memoryBytes"] // 1024**2
            if (moe_cache_fit or explicit_moe) and "moe-cache-fit" not in options:
                # Older builds do not count every drafter in moe-cache-fit, so size the expert cache from remaining VRAM.
                if explicit_n_cpu_moe is None:
                    options["cpu-moe"] = "true"
                if explicit_cache_mib is None:
                    if moe_cache_mib is not None and moe_cache_mib > 0:
                        options["moe-cache-mib"] = moe_cache_mib
                    elif moe_cache_fit:
                        avail_mib = max(0, (gpu_total_bytes - drafter["memoryBytes"]) // 1024**2 - 2048)
                        options["moe-cache-mib"] = max(256, avail_mib // 3) if avail_mib >= 768 else avail_mib // 2
        elif explicit_moe and explicit_cache_mib is None and moe_cache_mib is not None and moe_cache_mib > 0:
            options["moe-cache-mib"] = moe_cache_mib
        extra, _, _ = self._resolve_launch_flags(binary, self._flags_context(entry, ctx_len), profile)
        flags = iter(extra)
        for flag in flags:
            if flag == "--no-kv-offload":
                options["kv-offload"] = "false"
            else:
                options[flag.removeprefix("--")] = next(flags)

        # What the user asked for wins over what the app worked out.
        options.update(_profile_options(profile))

        preset_path = self.gguf_store.catalog_path.with_name(f"llama-preset-{port}.ini")
        lines = ["version = 1", "", f"[{_PRESET_SECTION}]"]
        lines.extend(f"{key} = {value}" for key, value in options.items())
        lines.append("load-on-startup = true")
        preset_path.parent.mkdir(parents=True, exist_ok=True)
        preset_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        cmd = llama_server_command_prefix(binary)
        cmd.extend(["--host", host, "--port", str(port), "--models-preset", str(preset_path)])
        if self.mode == "opencl":
            if gpu_layers != 0:
                cmd.extend(["--device", opencl_device or "GPUOpenCL", "--n-gpu-layers", str(gpu_layers if gpu_layers is not None else "all")])
            else:
                cmd.extend(["--n-gpu-layers", "0"])
        # llama accepts requests from any web page unless told otherwise.
        cmd.extend(["--models-max", "1", "--no-models-autoload", "--offline", "--cors-origins", "localhost"])
        return cmd, "\n".join(lines) + "\n", folder

    def _needs_moe_cache_fit(
        self,
        binary: str,
        entry: dict[str, Any],
        env_report: dict[str, Any] | None,
        gpu_layers: int | None,
        *,
        moe_mode: str | None = None,
    ) -> bool:
        """True for a mixture-of-experts model too big for the GPU, unless the user placed layers or forced GPU."""
        if moe_mode in ("gpu", "cpu_experts"):
            return False
        meta = entry.get("ggufMeta") or {}
        if self.mode != "cuda" or gpu_layers is not None or not meta.get("expertCount"):
            return False
        self._probe_cli_flags(binary)
        gpus = (env_report or {}).get("gpus") or []
        total = next((g.get("totalVramBytes") for g in gpus if isinstance(g, dict) and g.get("vendor") == "nvidia"), None)
        # llama keeps 1 GiB free and Windows uses about another.
        return bool(self._supports_moe_cache_fit and total and int(entry.get("sizeBytes") or 0) > total - 2 * 1024**3)

    def _moe_split_context(
        self, binary: str, entry: dict[str, Any], llama_cfg: dict[str, Any], reserve_mib: int, drafter: dict[str, Any] | None
    ) -> int:
        """The context llama itself picks beside the GPU part of a split mixture-of-experts model, up to 128K."""
        most = min(MOE_SPLIT_CONTEXT, self._flags_context(entry, 0))
        cautious = min(32768, most)  # when llama cannot tell
        model_path = str(entry.get("entryPath") or "")
        if not Path(model_path).is_file() or is_standalone_llama_server(binary):
            return cautious
        # fit-params does not load the drafter or the vision part, so their memory is set aside.
        mmproj = Path(str(entry.get("mmprojPath") or ""))
        aside = int(drafter["memoryBytes"]) if drafter else 0
        aside += mmproj.stat().st_size if mmproj.is_file() else 0
        cmd = [
            *llama_server_command_prefix(binary)[:-1], "fit-params", "--model", model_path, "--cpu-moe",
            "--fit-target", str(reserve_mib + aside // 1024**2),
        ]
        for key, flag in (("kvCacheTypeK", "--cache-type-k"), ("kvCacheTypeV", "--cache-type-v")):
            if llama_cfg.get(key):
                cmd.extend([flag, str(llama_cfg[key])])
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15,
                stdin=subprocess.DEVNULL, creationflags=_CREATE_NO_WINDOW, check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return cautious
        picked = re.search(r"^-c (\d+)", proc.stdout or "", re.MULTILINE) if proc.returncode == 0 else None
        return min(most, int(picked.group(1))) if picked and int(picked.group(1)) else cautious

    def _fitted_gpu_bytes(
        self,
        binary: str,
        entry: dict[str, Any],
        ctx_len: int,
        extra_options: list[str],
    ) -> tuple[int, int] | None:
        """Measure GPU and host memory bytes via `llama fit-params --fit-print on`."""
        model_path = str(entry.get("entryPath") or "")
        if not model_path or not Path(model_path).is_file() or is_standalone_llama_server(binary):
            return None
        try:
            proc = subprocess.run(
                [
                    *llama_server_command_prefix(binary)[:-1],
                    "fit-params",
                    "--model",
                    model_path,
                    "--fit-print",
                    "on",
                    "--ctx-size",
                    str(max(1024, ctx_len)),
                    *extra_options,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
                stdin=subprocess.DEVNULL,
                creationflags=_CREATE_NO_WINDOW,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if proc.returncode != 0:
            return None
        gpu = ram = 0
        for device, *amounts in _FIT_PRINT_RE.findall(proc.stdout or ""):
            size = sum(int(amount) for amount in amounts) * 1024**2
            if device == "Host":
                ram += size
            else:
                gpu += size
        return (gpu, ram) if gpu else None

    def _resolve_moe_cache_mib(
        self,
        binary: str,
        entry: dict[str, Any],
        profile: dict[str, Any] | None,
        *,
        ctx_len: int,
        gpu_total_bytes: int,
        drafter: dict[str, Any] | None,
        explicit_moe: bool,
    ) -> int | None:
        """Compute an expert-cache budget from actual fit-params GPU memory when not explicitly configured."""
        if self.mode != "cuda" or gpu_total_bytes <= 0:
            return None
        llama_cfg = profile.get("llama") if isinstance(profile, dict) and isinstance(profile.get("llama"), dict) else {}
        if llama_cfg.get("moeCacheMib") is not None:
            return int(llama_cfg["moeCacheMib"])
        fit_opts: list[str] = []
        if llama_cfg.get("nCpuMoe") is not None:
            fit_opts.extend(["--n-cpu-moe", str(llama_cfg["nCpuMoe"])])
        elif explicit_moe or drafter:
            fit_opts.append("--cpu-moe")
        used = self._fitted_gpu_bytes(binary, entry, self._flags_context(entry, ctx_len), fit_opts)
        if used is None:
            return None
        extra_gpu = int(drafter["memoryBytes"]) if drafter else 0
        budget = moe_cache_budget_mib(used[0], gpu_total_bytes, extra_gpu_bytes=extra_gpu)
        return budget if budget > 0 else None

    def server_log(self) -> list[str]:
        """The last lines the app's own server printed."""
        return list(self._stderr_tail)

    def stop_if_drafting_with(self, drafter_id: str) -> None:
        if self.is_owned_running() and self._loaded_drafter == drafter_id:
            self.stop_owned()

    def _select_drafter(
        self, binary: str | None, entry: dict[str, Any], profile: dict[str, Any] | None
    ) -> tuple[dict[str, Any] | None, str | None]:
        llama_cfg = profile.get("llama") if isinstance(profile, dict) and isinstance(profile.get("llama"), dict) else {}
        drafter, note = drafters.selected(entry, self.hf_cache_dir, llama_cfg.get("drafter"))
        if drafter:
            if binary:
                self._probe_cli_flags(binary)
            # An estimate can use already-known capabilities without spawning llama.
            if (binary or self._help_text) and drafter["specType"] not in self._help_text:
                return None, f"This llama.cpp cannot run {drafter['method']} drafters, so replies run without it."
            if drafter["path"] and _cuts_preset_value(Path(drafter["path"]).as_posix()):
                return None, "The drafter's folder name has ' #' or ' ;', so replies run without it."
        return drafter, note

    def _drain_stderr(self, pipe: Any) -> None:
        try:
            for raw in iter(pipe.readline, b""):
                line = raw.decode("utf-8", errors="replace").strip()
                if line:
                    self._stderr_tail.append(line)
        except (OSError, ValueError):
            pass
        finally:
            try:
                pipe.close()
            except (OSError, ValueError):
                pass

    def _compute_launch_params(
        self,
        entry: dict[str, Any],
        env_report: dict[str, Any] | None,
        profile: dict[str, Any] | None = None,
        drafter_bytes: int = 0,
    ) -> tuple[int, int | str | None, int, list[str]]:
        """Compute (ctx_len, gpu_layers, threads, disclosures) from hardware, GGUF metadata, and profile.

        ctx_len 0 leaves the context to `llama serve` (the model's own, fitted to free memory).
        gpu_layers None leaves GPU layer placement to `llama serve` (its --fit default).
        """
        disclosures: list[str] = []
        mem = (env_report or {}).get("memory") or get_memory_info()
        gpus = (env_report or {}).get("gpus") or []
        nv_gpu = next((g for g in gpus if isinstance(g, dict) and g.get("vendor") == "nvidia"), None)

        prof_ctx = profile.get("contextSize") if isinstance(profile, dict) else None
        has_prof_ctx = isinstance(prof_ctx, int) and prof_ctx > 0
        meta = entry.get("ggufMeta") or {}
        max_model_ctx = int(meta["contextLength"]) if isinstance(meta.get("contextLength"), int) and meta["contextLength"] > 0 else None
        llama_cfg = profile.get("llama") if isinstance(profile, dict) and isinstance(profile.get("llama"), dict) else {}

        def fit_at(context: int, *, extra_vram_bytes: int = drafter_bytes) -> dict[str, Any]:
            return estimate_llama_fit(
                int(entry.get("sizeBytes") or 0),
                runtime_id=self.runtime_id,
                avail_phys_bytes=int(mem["availBytes"]),
                total_phys_bytes=int(mem["totalBytes"]),
                total_vram_bytes=(nv_gpu or {}).get("totalVramBytes") if nv_gpu else None,
                free_vram_bytes=usable_gpu_bytes(nv_gpu),
                context_length=context,
                model_name=str(entry.get("name") or ""),
                quant=str(entry.get("precision") or ""),
                layer_count=meta.get("blockCount") if isinstance(meta.get("blockCount"), int) else None,
                architecture=str(meta.get("architecture") or ""),
                head_count_kv=meta.get("headCountKv") if isinstance(meta.get("headCountKv"), int) else None,
                global_head_count_kv=meta.get("globalHeadCountKv"),
                head_dim_k=meta.get("headDimK") if isinstance(meta.get("headDimK"), int) else None,
                head_dim_v=meta.get("headDimV") if isinstance(meta.get("headDimV"), int) else None,
                kv_type_k=llama_cfg.get("kvCacheTypeK"),
                kv_type_v=llama_cfg.get("kvCacheTypeV"),
                attention_layers=meta.get("attentionLayers") if isinstance(meta.get("attentionLayers"), int) else None,
                extra_vram_bytes=extra_vram_bytes,
                is_moe=is_moe,
                slots=llama_cfg.get("parallel") or 4,
                kv_in_ram=llama_cfg.get("noKvOffload") is True,
            )

        is_moe = bool(meta.get("expertCount"))
        native_ctx = self._flags_context(entry, 0)
        if has_prof_ctx or self.context_override:
            ctx_len = int(prof_ctx) if has_prof_ctx else int(self.context_override)
            if max_model_ctx and ctx_len > max_model_ctx:
                if has_prof_ctx:
                    disclosures.append(
                        f"Profile contextSize ({ctx_len}) exceeded model maximum ({max_model_ctx}); clamped to {max_model_ctx}."
                    )
                ctx_len = max_model_ctx
        elif self.mode == "cuda" and llama_cfg.get("noKvOffload") is True:
            # llama serve does not size a context kept in system RAM, so pick the most of the model's own that fits there.
            ctx_len = gpu_chat_context(native_ctx, fit_at, is_moe)
        elif (
            self.mode == "cuda" and not is_moe and llama_cfg.get("gpuLayers") is None
            and fit_at(min(4096, native_ctx)).get("offloadMode") not in ("full_gpu", "unknown")
        ):
            # Part of the model runs from system RAM whatever the context, so do not let llama shrink it to 4K as well.
            ctx_len = split_context(native_ctx, is_moe, fit_at)
        elif self.mode == "opencl":
            # Every layer is asked for on the GPU, so the context has to fit the Adreno's own limit from the start.
            ctx_len = gpu_chat_context(native_ctx, fit_at, is_moe)
        elif self.mode == "cuda":
            # llama serve fits the model's own context to free GPU memory (its --fit default).
            ctx_len = 0
        else:
            # On CPU llama serve does not shrink the context to fit, so pick the most of the model's own that fits RAM.
            ctx_len = chat_context_for_memory(self._flags_context(entry, 0), fit_at)

        prof_ngl = llama_cfg.get("gpuLayers")
        gpu_layers: int | str | None
        if self.mode == "cpu":
            gpu_layers = 0
            if isinstance(prof_ngl, int) and prof_ngl > 0:
                disclosures.append(
                    f"Profile llama.gpuLayers ({prof_ngl}) ignored on CPU runtime (using 0 GPU layers)."
                )
        elif self.mode == "opencl":
            if isinstance(prof_ngl, int):
                gpu_layers = prof_ngl
            else:
                opencl_fit = fit_at(ctx_len or self._flags_context(entry, 0))
                offload = opencl_fit.get("offloadMode")
                rec_ngl = opencl_fit.get("recommendedGpuLayers")
                if opencl_fit.get("tier") in ("comfortable", "tight") and offload == "full_gpu":
                    gpu_layers = "all"
                elif offload == "partial_gpu" and isinstance(rec_ngl, int) and rec_ngl > 0:
                    gpu_layers = rec_ngl
                    disclosures.append(
                        f"Memory fits partial Adreno OpenCL offload ({rec_ngl} layers); remaining layers run on CPU."
                    )
                else:
                    gpu_layers = 0
                    disclosures.append(
                        "Insufficient shared memory for Adreno OpenCL offload; falling back to CPU (--n-gpu-layers 0)."
                    )
        elif isinstance(prof_ngl, int):
            gpu_layers = prof_ngl
        else:
            gpu_layers = None

        cpu_info = (env_report or {}).get("cpu") or {}
        physical = cpu_info.get("physicalCores")
        logical = int(cpu_info.get("logicalCores") or os.cpu_count() or 4)
        threads = int(physical) if isinstance(physical, int) and physical > 0 else max(2, min(16, logical // 2 or 2))
        return ctx_len, gpu_layers, threads, disclosures

    def _drafter_fit_ctx(
        self,
        entry: dict[str, Any],
        env_report: dict[str, Any] | None,
        profile: dict[str, Any] | None,
        drafter: dict[str, Any],
    ) -> int:
        """Largest GPU-fitting context (up to 32K) alongside a drafter, or 0 to use llama.cpp's 4K floor."""
        cap = min(32768, self._flags_context(entry, 0))
        if self.mode != "cuda":
            return cap
        mem = (env_report or {}).get("memory") or get_memory_info()
        gpus = (env_report or {}).get("gpus") or []
        nv_gpu = next((g for g in gpus if isinstance(g, dict) and g.get("vendor") == "nvidia"), None)
        if not nv_gpu:
            return cap
        meta = entry.get("ggufMeta") or {}
        llama_cfg = profile.get("llama") if isinstance(profile, dict) and isinstance(profile.get("llama"), dict) else {}
        return (
            largest_fitting_context(
                cap,
                lambda ctx: estimate_llama_fit(
                    int(entry.get("sizeBytes") or 0),
                    runtime_id=self.runtime_id,
                    avail_phys_bytes=int(mem["availBytes"]),
                    total_phys_bytes=int(mem["totalBytes"]),
                    total_vram_bytes=nv_gpu.get("totalVramBytes"),
                    free_vram_bytes=nv_gpu.get("freeVramBytes"),
                    context_length=ctx,
                    model_name=str(entry.get("name") or ""),
                    quant=str(entry.get("precision") or ""),
                    layer_count=meta.get("blockCount") if isinstance(meta.get("blockCount"), int) else None,
                    architecture=str(meta.get("architecture") or ""),
                    head_count_kv=meta.get("headCountKv") if isinstance(meta.get("headCountKv"), int) else None,
                    global_head_count_kv=meta.get("globalHeadCountKv"),
                    head_dim_k=meta.get("headDimK") if isinstance(meta.get("headDimK"), int) else None,
                    head_dim_v=meta.get("headDimV") if isinstance(meta.get("headDimV"), int) else None,
                    kv_type_k=llama_cfg.get("kvCacheTypeK"),
                    kv_type_v=llama_cfg.get("kvCacheTypeV"),
                    attention_layers=meta.get("attentionLayers") if isinstance(meta.get("attentionLayers"), int) else None,
                    extra_vram_bytes=int(drafter.get("memoryBytes") or 0),
                    is_moe=bool(meta.get("expertCount")),
                    slots=llama_cfg.get("parallel") or 4,
                ),
            )
            or 0
        )

    def _format_launch_error(self, code: int | None) -> str:
        lines = list(self._stderr_tail)
        # A rejected setting is one plain line followed by pages of usage help.
        rejected = [line for line in lines if "error while handling argument" in line]
        errors = rejected or [line for line in lines if " E " in line]
        tail = " | ".join((errors or lines)[-8:])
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
            hf_models = list_hf_cached_models(
                self._resolve_binary(),
                cache_dir=self.hf_cache_dir,
                use_cache_env=self._custom_hf_cache_dir is not None,
            )
            installed = hf_models or self.gguf_store.list_installed_models()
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
        for field in ("reasoningBudget", "reasoningEffort"):
            if think_cfg.get(field) is not None:
                unapplied.append(field)
        llama_cfg = profile.get("llama") if isinstance(profile.get("llama"), dict) else {}
        for field in ("gpuLayers", "flashAttn", "kvCacheTypeK", "kvCacheTypeV", "noKvOffload", "drafter", "moeMode", *LLAMA_SERVER_KEYS, "extraOptions"):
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
        wait_seconds: float = 300.0,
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

        prof = profile if isinstance(profile, dict) else {}
        params_key = (
            model,
            json.dumps({k: prof.get(k) for k in ("contextSize", "llama")}, sort_keys=True, default=str),
        )
        drafter, drafter_note = self._select_drafter(binary, entry, profile)
        if self.is_owned_running():
            ready = self._model_state()[0] in ("loaded", "sleeping")
        if self.is_owned_running() and ready and self._loaded_params_key == params_key and self._loaded_params:
            ctx_len, gpu_layers, threads, param_disclosures = self._loaded_params
        else:
            if self.mode != "cuda" or (prof.get("llama") or {}).get("noKvOffload") is True:
                # The context is sized to free memory here, so the model being replaced has to give its own back first.
                running = self.is_owned_running()
                self.stop_owned()
                self.refresh_free_memory(env_report, settle=running)
            ctx_len, gpu_layers, threads, param_disclosures = self._compute_launch_params(
                entry, env_report, profile=profile,
                # On an NVIDIA card llama serve makes room for the drafter itself.
                drafter_bytes=int(drafter["memoryBytes"]) if drafter and self.mode != "cuda" else 0,
            )
        _, sig_part, flag_disclosures = self._resolve_launch_flags(
            binary, self._flags_context(entry, ctx_len), profile=profile
        )
        launch_disclosures = [*param_disclosures, *flag_disclosures]
        llama_cfg = prof.get("llama") if isinstance(prof.get("llama"), dict) else {}
        moe_mode = llama_cfg.get("moeMode")
        explicit_n_cpu_moe = llama_cfg.get("nCpuMoe")
        explicit_cpu_moe = moe_mode == "cpu_experts" and explicit_n_cpu_moe is None
        explicit_moe = explicit_cpu_moe or explicit_n_cpu_moe is not None
        moe_cache_fit = (
            False
            if explicit_moe
            else self._needs_moe_cache_fit(binary, entry, env_report, gpu_layers, moe_mode=moe_mode)
        )
        moe_split_active = explicit_moe or moe_cache_fit
        if moe_split_active:
            launch_disclosures.append(
                "This model is bigger than your graphics card, so part of it runs from system memory."
                if moe_cache_fit
                else "MoE experts run from system memory with a GPU expert cache."
            )

        server_options = _profile_options(profile)
        if RISKY_OPTIONS & set(server_options):
            launch_disclosures.append("Extra options let this model use tools or other programs on this PC.")
        launch_sig = (
            model, ctx_len, gpu_layers, sig_part, drafter["id"] if drafter else None,
            moe_mode, moe_cache_fit,
            tuple(sorted((k, str(v)) for k, v in server_options.items())),
        )
        if drafter_note:
            launch_disclosures.append(drafter_note)

        if self.is_owned_running() and self._loaded_launch_signature == launch_sig and ready:
            return {
                "ready": True,
                "model": model,
                "switched": False,
                "contextLength": self._active_ctx_len or ctx_len,
                "gpuLayers": gpu_layers,
                "drafter": self._loaded_drafter,
                "moeSplit": self._loaded_moe_split,
                "moeCacheMib": self._loaded_moe_cache_mib,
                "disclosures": [*launch_disclosures, *([self._drafter_note] if self._drafter_note else [])],
            }


        gpus = (env_report or {}).get("gpus") or []
        gpu_total = next((g.get("totalVramBytes") for g in gpus if isinstance(g, dict) and g.get("vendor") == "nvidia"), None)
        failed_note: str | None = None
        attempts = [drafter, None] if drafter else [None]
        crowded_note = "The drafter left too little room for longer chats, so replies run without it."
        # A drafter, chosen or automatic, is dropped for room unless the user set the context as well.
        automatic = bool(drafter) and not (prof.get("contextSize") or self.context_override)
        pair = (model, drafter["id"] if drafter else "")
        enough = min(16_384, self._flags_context(entry, 0))
        if automatic and pair in self._crowded_by_drafter:
            attempts, failed_note = [None], crowded_note
        for attempt in attempts:
            self._last_launch_moe_split = moe_split_active
            self._last_launch_moe_cache_mib = int(llama_cfg.get("moeCacheMib") or 0) if moe_split_active else 0
            try:
                used_ctx = self._launch(
                    binary, entry, env_report, model, profile,
                    ctx_len=ctx_len, gpu_layers=gpu_layers, threads=threads, moe_cache_fit=moe_cache_fit,
                    drafter=attempt, gpu_total_bytes=int(gpu_total or 0), wait_seconds=wait_seconds,
                )
            except RuntimeError as exc:
                if self.mode == "opencl" and gpu_layers != 0 and "invalid device" in str(exc).lower():
                    gpu_layers = 0
                    launch_disclosures.append(
                        "OpenCL device unavailable in this session; fell back to CPU (--n-gpu-layers 0)."
                    )
                    used_ctx = self._launch(
                        binary, entry, env_report, model, profile,
                        ctx_len=ctx_len, gpu_layers=0, threads=threads, moe_cache_fit=moe_cache_fit,
                        drafter=attempt, gpu_total_bytes=0, wait_seconds=wait_seconds,
                    )
                elif attempt is None:
                    raise
                else:
                    failed_note = "The drafter could not be loaded, so replies run without it."
                    continue
            if attempt and automatic and used_ctx < enough:
                self._crowded_by_drafter.add(pair)
                failed_note = crowded_note
                if self.mode != "cuda":
                    ctx_len, gpu_layers, threads, param_disclosures = self._compute_launch_params(entry, env_report, profile=profile)
                    launch_sig = (model, ctx_len, gpu_layers, *launch_sig[3:])  # or the next message loads it again
                continue
            self._loaded_params_key = params_key
            self._loaded_params = (ctx_len, gpu_layers, threads, param_disclosures)
            self._loaded_model = model
            self._loaded_drafter = attempt["id"] if attempt else None
            self._loaded_moe_split = self._last_launch_moe_split
            self._loaded_moe_cache_mib = self._last_launch_moe_cache_mib
            self._drafter_note = failed_note
            self._active_ctx_len = used_ctx
            self._loaded_launch_signature = launch_sig
            self._load_state = "ready"
            self._last_error = None
            all_disclosures = [*launch_disclosures]
            if failed_note:
                all_disclosures.append(failed_note)
            if self._startup_device_note:
                all_disclosures.append(self._startup_device_note)
            return {
                "ready": True,
                "model": model,
                "switched": True,
                "contextLength": used_ctx,
                "gpuLayers": gpu_layers,
                "drafter": self._loaded_drafter,
                "moeSplit": self._loaded_moe_split,
                "moeCacheMib": self._loaded_moe_cache_mib,
                "loadedDevice": self._loaded_device_detail,
                "disclosures": all_disclosures,
            }
        raise AssertionError("unreachable")

    def _verify_startup_logs(self, *, requested_opencl: bool) -> None:
        """Verify OpenCL device initialization and layer offload from llama-server startup logs."""
        lines = list(self._stderr_tail)
        joined = "\n".join(lines)
        offload_match = _OFFLOAD_LAYERS_RE.search(joined)
        opencl_seen = bool(_OPENCL_INIT_RE.search(joined))
        self._startup_device_note = None
        if offload_match:
            offloaded, total = int(offload_match.group(1)), int(offload_match.group(2))
            if requested_opencl and offloaded > 0:
                self._loaded_device_detail = f"OpenCL ({offloaded}/{total} layers)"
                return
            if requested_opencl and offloaded == 0:
                self._loaded_device_detail = "CPU fallback (0 layers offloaded)"
                self._startup_device_note = "OpenCL offload did not place layers on GPU; running on CPU."
                return
            if offloaded > 0:
                self._loaded_device_detail = f"{self.mode.upper()} ({offloaded}/{total} layers)"
                return
        if requested_opencl:
            if opencl_seen:
                self._loaded_device_detail = "OpenCL"
            else:
                self._loaded_device_detail = "OpenCL (unverified in logs)"
        else:
            self._loaded_device_detail = "CUDA" if self.mode == "cuda" else "CPU"

    def _launch(
        self,
        binary: str,
        entry: dict[str, Any],
        env_report: dict[str, Any] | None,
        model: str,
        profile: dict[str, Any] | None,
        *,
        ctx_len: int,
        gpu_layers: int | str | None,
        threads: int,
        moe_cache_fit: bool,
        drafter: dict[str, Any] | None,
        gpu_total_bytes: int,
        wait_seconds: float,
    ) -> int:
        """Start the server once and wait for the model; return the context it serves."""
        running = self.is_owned_running()
        self.stop_owned()
        self.refresh_free_memory(env_report, settle=running)
        parsed = urllib.parse.urlsplit(self.base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 18182

        fit_ctx = self._drafter_fit_ctx(entry, env_report, profile, drafter) if (drafter and not ctx_len) else None
        llama_cfg = profile.get("llama") if isinstance(profile, dict) and isinstance(profile.get("llama"), dict) else {}
        explicit_moe = llama_cfg.get("moeMode") == "cpu_experts" or llama_cfg.get("nCpuMoe") is not None
        moe_cache_mib: int | None = None
        llama_sizes_moe = not explicit_moe and self._llama_sizes_moe(binary, moe_cache_fit, drafter)
        if (moe_cache_fit or explicit_moe) and self.mode == "cuda" and not llama_sizes_moe:
            moe_cache_mib = self._resolve_moe_cache_mib(
                binary,
                entry,
                profile,
                ctx_len=ctx_len or (fit_ctx or 0),
                gpu_total_bytes=gpu_total_bytes,
                drafter=drafter,
                explicit_moe=explicit_moe,
            )
        self._last_launch_moe_split = bool(moe_cache_fit or explicit_moe)
        self._last_launch_moe_cache_mib = int(moe_cache_mib or llama_cfg.get("moeCacheMib") or 0) if self._last_launch_moe_split else 0
        opencl_device = None
        if self.mode == "opencl" and env_report:
            rt_bin = ((env_report.get("runtimes") or {}).get("llama-opencl") or {}).get("binary") or {}
            opencl_device = rt_bin.get("openclDevice") or "GPUOpenCL"
        cmd, _, preset_folder = self._build_launch_command(
            binary=binary,
            entry=entry,
            host=host,
            port=port,
            ctx_len=ctx_len,
            gpu_layers=gpu_layers,
            threads=threads,
            model=model,
            profile=profile,
            moe_cache_fit=moe_cache_fit,
            drafter=drafter,
            gpu_total_bytes=gpu_total_bytes,
            fit_ctx=fit_ctx,
            moe_cache_mib=moe_cache_mib,
            opencl_device=opencl_device,
        )

        self._stderr_tail.clear()
        self._last_error = None
        self._loaded_device_detail = None
        self._startup_device_note = None
        self._load_state = "loading"

        sub_env, proc_cwd = self._llama_process_env(binary, env_report)
        with self._lock:
            self._process = subprocess.Popen(
                cmd,
                # The model process logs to stdout and the server to stderr.
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                cwd=preset_folder or proc_cwd,
                env=sub_env,
                creationflags=_CREATE_NO_WINDOW,
            )
            proc = self._process
            if proc.stdout is not None:
                threading.Thread(target=self._drain_stderr, args=(proc.stdout,), daemon=True).start()

        deadline = time.monotonic() + wait_seconds
        while time.monotonic() < deadline:
            state, failed = self._model_state()
            if state == "loaded":
                self._verify_startup_logs(requested_opencl=(self.mode == "opencl" and gpu_layers != 0))
                if llama_sizes_moe:
                    picked = _MOE_CACHE_PICKED_RE.search("\n".join(self._stderr_tail))
                    if picked:
                        self._last_launch_moe_cache_mib = int(picked.group(1))
                # Report what llama actually allocated.
                return self._probe_live_context(timeout=2.0) or ctx_len or self._flags_context(entry, 0)
            if failed or proc.poll() is not None:
                time.sleep(0.2)  # let the last log lines arrive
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
        self._loaded_params_key = None
        self._loaded_params = None
        self._loaded_drafter = None
        self._loaded_moe_split = False
        self._loaded_device_detail = None
        self._startup_device_note = None
        self._loaded_moe_cache_mib = 0
        self._drafter_note = None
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
        eff_think, active_sampling, disclosures = self.resolve_think_and_sampling(
            enable_think,
            profile,
            unsupported_message="Thinking is unsupported for this model per profile; sent without thinking mode.",
        )
        think_cfg = profile.get("think") if isinstance(profile, dict) and isinstance(profile.get("think"), dict) else {}
        include_think_kwarg = think_cfg.get("supported") is not False

        base_payload: dict[str, Any] = {
            "model": _PRESET_SECTION if self.is_owned_running() else model,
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
        live_ctx: int | None = None,
        probe_live: bool = True,
    ) -> int:
        if probe_live and live_ctx is None:
            live_ctx = self._probe_live_context()
        if live_ctx is not None and (model is None or not self._loaded_model or model == self._loaded_model):
            return live_ctx
        if self._active_ctx_len and (model is None or model == self._loaded_model):
            return self._active_ctx_len
        if isinstance(profile, dict) and isinstance(profile.get("contextSize"), int) and profile["contextSize"] > 0:
            return int(profile["contextSize"])
        if self.context_override:
            return int(self.context_override)
        rec_ctx = int(((env_report or {}).get("recommendation") or {}).get("recommendedContext") or 4096)
        return rec_ctx

    def default_prompt_char_budget(self, env_report: dict[str, Any] | None = None) -> int:
        return compute_prompt_char_budget(self.effective_context_tokens(env_report))
