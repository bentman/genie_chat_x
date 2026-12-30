"""Runtime registry, persisted user runtime preferences, and cross-runtime model helpers."""

from __future__ import annotations

import json
import re
import subprocess
import threading
from pathlib import Path
from typing import Any

from app.api.geniex import DEFAULT_KEEPALIVE_SECONDS, GenieXManager
from app.environment import app_data_dir, detect_environment
from app.runtimes.base import RuntimeAdapter
from app.runtimes.profiles import GENIEX_APP_OPTIONS, MAX_TOKENS_SETTING, parse_extra_options
from app.runtimes.geniex_adapter import GenieXAdapter
from app.runtimes.llamacpp_adapter import DEFAULT_LLAMA_BASE_URL, GgufModelStore, LlamaCppAdapter

SUPPORTED_RUNTIMES = ("geniex", "llama-cuda", "llama-opencl", "llama-cpu")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class RuntimeConfigStore:
    """Thread-safe atomic persistence for runtime preferences and optional custom paths."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (app_data_dir() / "runtime_config.json")
        self._lock = threading.Lock()

    def _defaults(self) -> dict[str, Any]:
        return {
            "preferredRuntime": None,
            "llamaServerPath": "",
            "contextSize": None,
            "keepAliveSeconds": DEFAULT_KEEPALIVE_SECONDS,
            "geniexOptions": "",
        }

    def get(self) -> dict[str, Any]:
        cfg = self._defaults()
        with self._lock:
            if self.path.is_file():
                try:
                    loaded = json.loads(self.path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        for key in cfg:
                            if key in loaded:
                                cfg[key] = loaded[key]
                except (OSError, json.JSONDecodeError):
                    pass
        if cfg["preferredRuntime"] not in SUPPORTED_RUNTIMES:
            cfg["preferredRuntime"] = None
        cfg["llamaServerPath"] = str(cfg.get("llamaServerPath") or "").strip()
        cfg["geniexOptions"] = str(cfg.get("geniexOptions") or "").strip()
        ctx = cfg.get("contextSize")
        cfg["contextSize"] = int(ctx) if isinstance(ctx, int) and 1024 <= ctx <= MAX_TOKENS_SETTING else None
        ka = cfg.get("keepAliveSeconds")
        cfg["keepAliveSeconds"] = (
            int(ka) if isinstance(ka, int) and 60 <= ka <= 86400 else DEFAULT_KEEPALIVE_SECONDS
        )
        return cfg

    def update(self, patch: dict[str, Any]) -> dict[str, Any]:
        current = self.get()
        if "preferredRuntime" in patch:
            rt = patch["preferredRuntime"]
            if rt is not None and rt != "" and rt not in SUPPORTED_RUNTIMES:
                raise ValueError(f"Unsupported runtime '{rt}'.")
            current["preferredRuntime"] = rt or None

        if "llamaServerPath" in patch:
            raw_path = str(patch["llamaServerPath"] or "").strip()
            if raw_path and not Path(raw_path).is_file():
                raise ValueError(f"llama.exe not found at: {raw_path}")
            current["llamaServerPath"] = raw_path

        if "geniexOptions" in patch:
            options = str(patch["geniexOptions"] or "").strip()
            parse_extra_options(options, GENIEX_APP_OPTIONS)
            current["geniexOptions"] = options

        if "contextSize" in patch:
            raw_ctx = patch["contextSize"]
            if raw_ctx is None or raw_ctx == "":
                current["contextSize"] = None
            else:
                try:
                    val = int(raw_ctx)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"contextSize must be an integer between 1024 and {MAX_TOKENS_SETTING:,}.") from exc
                if not (1024 <= val <= MAX_TOKENS_SETTING):
                    raise ValueError(f"contextSize must be between 1024 and {MAX_TOKENS_SETTING:,}.")
                current["contextSize"] = val

        if "keepAliveSeconds" in patch:
            raw_ka = patch["keepAliveSeconds"]
            if raw_ka is None or raw_ka == "":
                current["keepAliveSeconds"] = DEFAULT_KEEPALIVE_SECONDS
            else:
                try:
                    ka_val = int(raw_ka)
                except (TypeError, ValueError) as exc:
                    raise ValueError("keepAliveSeconds must be an integer between 60 and 86400.") from exc
                if not (60 <= ka_val <= 86400):
                    raise ValueError("keepAliveSeconds must be between 60 and 86400.")
                current["keepAliveSeconds"] = ka_val

        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(current, indent=2), encoding="utf-8")
            tmp.replace(self.path)

        return current


def suggest_replacement_model(missing_model: str, installed_choices: list[str]) -> str | None:
    """Pick the closest available model on the active runtime when a saved chat model is absent."""
    if not installed_choices:
        return None
    if missing_model in installed_choices:
        return missing_model

    target_tokens = {
        tok
        for tok in _TOKEN_RE.findall((missing_model or "").lower())
        if tok not in {"qualcomm", "hf", "local", "gguf", "w4a16", "w8a16", "q4", "k", "m", "s"}
    }
    if not target_tokens:
        return installed_choices[0]

    best_choice = installed_choices[0]
    best_score = -1
    for choice in installed_choices:
        tokens = set(_TOKEN_RE.findall(choice.lower()))
        score = len(target_tokens & tokens)
        if score > best_score:
            best_score = score
            best_choice = choice
    return best_choice


class RuntimeRegistry:
    """Manages runtime adapters, active selection, and owned-process shutdown."""

    def __init__(
        self,
        *,
        env_report: dict[str, Any] | None = None,
        config_store: RuntimeConfigStore | None = None,
        geniex_manager: GenieXManager | None = None,
        gguf_store: GgufModelStore | None = None,
        hf_cache_dir: Path | None = None,
        llama_base_url: str = DEFAULT_LLAMA_BASE_URL,
    ) -> None:
        self.config_store = config_store or RuntimeConfigStore()
        cfg = self.config_store.get()

        self.environment = env_report or detect_environment(
            custom_llama_path=cfg["llamaServerPath"] or None,
            llama_base_url=llama_base_url,
        )

        self.gguf_store = gguf_store or GgufModelStore()
        self.geniex_manager = geniex_manager or GenieXManager()

        self.adapters: dict[str, RuntimeAdapter] = {
            "geniex": GenieXAdapter(
                manager=self.geniex_manager,
                context_override=cfg["contextSize"],
                keepalive_seconds=cfg["keepAliveSeconds"],
                extra_options=cfg["geniexOptions"],
                hf_cache_dir=hf_cache_dir,
            ),
            "llama-cuda": LlamaCppAdapter(
                mode="cuda",
                gguf_store=self.gguf_store,
                hf_cache_dir=hf_cache_dir,
                base_url=llama_base_url,
                binary_path=cfg["llamaServerPath"] or None,
                context_override=cfg["contextSize"],
            ),
            "llama-opencl": LlamaCppAdapter(
                mode="opencl",
                gguf_store=self.gguf_store,
                hf_cache_dir=hf_cache_dir,
                base_url=llama_base_url,
                binary_path=cfg["llamaServerPath"] or None,
                context_override=cfg["contextSize"],
            ),
            "llama-cpu": LlamaCppAdapter(
                mode="cpu",
                gguf_store=self.gguf_store,
                hf_cache_dir=hf_cache_dir,
                base_url=llama_base_url,
                binary_path=cfg["llamaServerPath"] or None,
                context_override=cfg["contextSize"],
            ),
        }
        self._active_id = self._resolve_initial_runtime(cfg)

    def _resolve_initial_runtime(self, cfg: dict[str, Any]) -> str:
        runtimes = self.environment.get("runtimes") or {}
        pref = cfg.get("preferredRuntime")
        if pref and (runtimes.get(pref) or {}).get("status") == "detected":
            return str(pref)

        rec_default = (self.environment.get("recommendation") or {}).get("defaultRuntime")
        if rec_default in self.adapters:
            return str(rec_default)

        if pref in self.adapters:
            return str(pref)

        native_arch = (self.environment.get("os") or {}).get("nativeArch")
        return "geniex" if native_arch == "arm64" else "llama-cpu"

    def refresh_environment(self) -> dict[str, Any]:
        cfg = self.config_store.get()
        llama_cuda = self.adapters["llama-cuda"]
        assert isinstance(llama_cuda, LlamaCppAdapter)
        self.environment = detect_environment(
            custom_llama_path=cfg["llamaServerPath"] or None,
            llama_base_url=llama_cuda.base_url,
        )
        geniex_adapter = self.adapters["geniex"]
        if isinstance(geniex_adapter, GenieXAdapter):
            geniex_adapter.context_override = cfg["contextSize"]
            geniex_adapter.keepalive_seconds = cfg["keepAliveSeconds"]
            geniex_adapter.extra_options = cfg["geniexOptions"]
        for rid in ("llama-cuda", "llama-opencl", "llama-cpu"):
            adapter = self.adapters[rid]
            if isinstance(adapter, LlamaCppAdapter):
                adapter.binary_path = cfg["llamaServerPath"] or None
                adapter.context_override = cfg["contextSize"]
        return self.environment

    def available_runtimes(self) -> list[dict[str, Any]]:
        """Return runtime options relevant to this host architecture (never showing ARM64 GenieX on x64)."""
        rt_env = self.environment.get("runtimes") or {}
        native_arch = (self.environment.get("os") or {}).get("nativeArch")
        options: list[dict[str, Any]] = []
        for rid in SUPPORTED_RUNTIMES:
            info = rt_env.get(rid) or {}
            status = str(info.get("status") or "missing")
            if native_arch == "x64" and rid in {"geniex", "llama-opencl"}:
                continue
            if native_arch == "arm64" and rid == "llama-cuda":
                continue
            adapter = self.adapters[rid]
            options.append(
                {
                    "id": rid,
                    "runtimeKind": info.get("runtimeKind"),
                    "backend": info.get("backend"),
                    "label": info.get("label") or adapter.display_name,
                    "status": status,
                    "reason": info.get("reason") or "",
                    "usable": status == "detected",
                }
            )
        return options

    def get_active(self) -> RuntimeAdapter:
        return self.adapters[self._active_id]

    def get(self, runtime_id: str) -> RuntimeAdapter:
        if runtime_id not in self.adapters:
            raise ValueError(f"Unsupported runtime '{runtime_id}'.")
        return self.adapters[runtime_id]

    def select(self, runtime_id: str) -> RuntimeAdapter:
        if runtime_id not in self.adapters:
            raise ValueError(f"Unsupported runtime '{runtime_id}'.")
        if runtime_id != self._active_id:
            prev = self.adapters[self._active_id]
            prev.stop_owned()
            self._active_id = runtime_id
        self.config_store.update({"preferredRuntime": runtime_id})
        return self.adapters[self._active_id]

    def stop_all_owned(self) -> list[str]:
        failures: list[str] = []
        for adapter in self.adapters.values():
            try:
                adapter.stop_owned()
            except (OSError, RuntimeError, TimeoutError, subprocess.SubprocessError) as exc:
                failures.append(f"{adapter.runtime_id}: {exc}")
        return failures
