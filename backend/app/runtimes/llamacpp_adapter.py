"""llama.cpp runtime adapter for model serving and download lifecycle."""

from __future__ import annotations

import http.client
import json
import os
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
    ModelActionError,
    estimate_llama_fit,
)
from app.api.model_catalog import chat_context_for_memory
from app.environment import (
    build_cuda_subprocess_env,
    find_llama_binary,
    inspect_llama_binary,
    llama_hf_cache_dir,
    llama_server_command_prefix,
)
from app.runtimes.base import RuntimeAdapter, RuntimeCapabilities, validate_loopback_base_url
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
                ]
        except (http.client.HTTPException, OSError, TimeoutError, json.JSONDecodeError, ValueError):
            pass
        finally:
            conn.close()
        return reachable, ready, models

    def _probe_live_context(self, timeout: float = 0.6) -> int | None:
        """Query `llama serve` /props for the actual allocated KV-cache n_ctx."""
        res = self._http_get_json("/props", timeout=timeout)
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
        if self._supports_no_kv_offload is None:
            self._supports_no_kv_offload = "--no-kv-offload" in help_text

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

        no_kvo_eff = False
        if llama_cfg.get("noKvOffload") is True:
            if self._supports_no_kv_offload:
                extra.append("-nkvo")
                no_kvo_eff = True
            else:
                disclosures.append("Installed llama.exe does not support --no-kv-offload; KV cache remains on GPU.")

        sig_part = (reasoning_fmt_eff, reasoning_budget_eff, flash_eff, kv_k_eff, kv_v_eff, no_kvo_eff)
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
        gpu_layers: int | None,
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
        cmd.extend(["--host", host, "--port", str(port)])
        # Left unset, llama serve uses the model's own context and fits it and the GPU layers to free memory.
        if ctx_len:
            cmd.extend(["-c", str(ctx_len)])
        if gpu_layers is not None:
            cmd.extend(["-ngl", str(gpu_layers)])
        cmd.extend(["-t", str(threads), "--alias", model])
        extra, _, _ = self._resolve_launch_flags(binary, self._flags_context(entry, ctx_len), profile)
        cmd.extend(extra)
        return cmd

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
        *,
        model_context: bool = False,
    ) -> tuple[int, int | None, int, list[str]]:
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

        def fit_at(context: int) -> dict[str, Any]:
            return estimate_llama_fit(
                int(entry.get("sizeBytes") or 0),
                runtime_id=self.runtime_id,
                avail_phys_bytes=int(mem["availBytes"]),
                total_phys_bytes=int(mem["totalBytes"]),
                total_vram_bytes=(nv_gpu or {}).get("totalVramBytes") if nv_gpu else None,
                free_vram_bytes=(nv_gpu or {}).get("freeVramBytes") if nv_gpu else None,
                context_length=context,
                model_name=str(entry.get("name") or ""),
                quant=str(entry.get("precision") or ""),
                layer_count=meta.get("blockCount") if isinstance(meta.get("blockCount"), int) else None,
                architecture=str(meta.get("architecture") or ""),
                head_count_kv=meta.get("headCountKv") if isinstance(meta.get("headCountKv"), int) else None,
                head_dim_k=meta.get("headDimK") if isinstance(meta.get("headDimK"), int) else None,
                head_dim_v=meta.get("headDimV") if isinstance(meta.get("headDimV"), int) else None,
                kv_type_k=llama_cfg.get("kvCacheTypeK"),
                kv_type_v=llama_cfg.get("kvCacheTypeV"),
                attention_layers=meta.get("attentionLayers") if isinstance(meta.get("attentionLayers"), int) else None,
            )

        if has_prof_ctx or self.context_override:
            ctx_len = int(prof_ctx) if has_prof_ctx else int(self.context_override)
            if max_model_ctx and ctx_len > max_model_ctx:
                if has_prof_ctx:
                    disclosures.append(
                        f"Profile contextSize ({ctx_len}) exceeded model maximum ({max_model_ctx}); clamped to {max_model_ctx}."
                    )
                ctx_len = max_model_ctx
        elif model_context or self.mode == "cuda":
            # llama serve fits the model's own context to free GPU memory (its --fit default).
            ctx_len = 0
        else:
            # On CPU llama serve does not shrink the context to fit, so pick the most of the model's own that fits RAM.
            ctx_len = chat_context_for_memory(self._flags_context(entry, 0), fit_at)

        prof_ngl = llama_cfg.get("gpuLayers")
        gpu_layers: int | None
        if self.mode == "cpu":
            gpu_layers = 0
            if isinstance(prof_ngl, int) and prof_ngl > 0:
                disclosures.append(
                    f"Profile llama.gpuLayers ({prof_ngl}) ignored on CPU runtime (using 0 GPU layers)."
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
        model_context: bool = False,
    ) -> dict[str, Any]:
        """Ensure the requested GGUF model is loaded in owned `llama serve` (or served externally).

        model_context: without a profile context size, let llama serve use the model's own context.
        """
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
            model_context,
            json.dumps({k: prof.get(k) for k in ("contextSize", "llama", "think")}, sort_keys=True, default=str),
        )
        if self.is_owned_running() and ready and self._loaded_params_key == params_key and self._loaded_params:
            ctx_len, gpu_layers, threads, param_disclosures = self._loaded_params
        else:
            ctx_len, gpu_layers, threads, param_disclosures = self._compute_launch_params(
                entry, env_report, profile=profile, model_context=model_context
            )
        _, sig_part, flag_disclosures = self._resolve_launch_flags(
            binary, self._flags_context(entry, ctx_len), profile=profile
        )
        launch_disclosures = [*param_disclosures, *flag_disclosures]
        launch_sig = (model, ctx_len, gpu_layers, sig_part)

        if self.is_owned_running() and self._loaded_launch_signature == launch_sig and ready:
            return {
                "ready": True,
                "model": model,
                "switched": False,
                "contextLength": self._active_ctx_len or ctx_len,
                "gpuLayers": gpu_layers,
                "disclosures": launch_disclosures,
            }

        self.stop_owned()

        parsed = urllib.parse.urlsplit(self.base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 18182

        cmd = self._build_launch_command(
            binary=binary,
            entry=entry,
            host=host,
            port=port,
            ctx_len=ctx_len,
            gpu_layers=gpu_layers,
            threads=threads,
            model=model,
            profile=profile,
        )

        self._stderr_tail.clear()
        self._last_error = None
        self._load_state = "loading"

        sub_env, proc_cwd = self._llama_process_env(binary, env_report)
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
                self._loaded_params_key = params_key
                self._loaded_params = (ctx_len, gpu_layers, threads, param_disclosures)
                if not ctx_len:
                    # llama serve chose the context; report what it actually allocated.
                    ctx_len = self._probe_live_context(timeout=2.0) or self._flags_context(entry, 0)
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
        self._loaded_params_key = None
        self._loaded_params = None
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
