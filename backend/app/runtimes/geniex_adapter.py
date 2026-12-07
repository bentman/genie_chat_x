"""Qualcomm GenieX runtime adapter preserving all existing ARM64 behavior."""

from __future__ import annotations

from typing import Any

from app.api.chat import DEFAULT_PROMPT_CHAR_BUDGET
from app.api.geniex import DEFAULT_KEEPALIVE_SECONDS, GenieXManager, find_geniex_binary
from app.api.models import ModelActionError
from app.api.models import list_installed_models as geniex_list_installed_models
from app.api.models import remove_model_variant as geniex_remove_model_variant
from app.runtimes.base import RuntimeAdapter, RuntimeCapabilities


class GenieXAdapter(RuntimeAdapter):
    """Thin adapter wrapping GenieXManager and GenieX CLI model operations."""

    runtime_id = "geniex"
    display_name = "Qualcomm GenieX (NPU / Adreno)"

    def __init__(
        self,
        manager: GenieXManager | None = None,
        *,
        context_override: int | None = None,
        keepalive_seconds: int = DEFAULT_KEEPALIVE_SECONDS,
    ) -> None:
        self.manager = manager or GenieXManager()
        self.context_override = context_override
        self.keepalive_seconds = keepalive_seconds

    @property
    def base_url(self) -> str:
        return self.manager.base_url

    def capabilities(self) -> RuntimeCapabilities:
        return RuntimeCapabilities(
            supportsAihub=True,
            supportsHfGguf=True,
            supportsLocalImport=True,
            supportsLocalLink=False,
            supportsMultiModel=True,
            supportsThink=True,
            supportsGpuOffload=False,
            supportsContextOverride=True,
            supportsVision=True,
        )

    def _find_cached_model(self, model: str) -> dict[str, Any] | None:
        base_name = model.rsplit(":", 1)[0].strip() if ":" in model else model.strip()
        try:
            installed = self.list_installed_models()
        except ModelActionError:
            return None
        for item in installed:
            if item.get("name") == base_name or item.get("name") == model:
                return item
        return None

    def _is_gguf_model(self, model: str | None) -> bool:
        if not model:
            return False
        cached = self._find_cached_model(model)
        if cached:
            return str(cached.get("runtime") or "") == "llama_cpp"
        if ":" in model:
            prec = model.rsplit(":", 1)[1].upper()
            if prec.startswith(("Q", "IQ", "F16", "F32", "BF16")) and not prec.startswith("W"):
                return True
        return "gguf" in model.lower()

    def supports_vision(self, model: str) -> bool | None:
        cached = self._find_cached_model(model)
        if not cached:
            return None
        mtype = str(cached.get("type") or "").lower()
        if mtype == "vlm":
            return True
        if mtype == "llm":
            return False
        return None

    def get_status(self, env_report: dict[str, Any] | None = None) -> dict[str, Any]:
        status = self.manager.get_status()
        qcom_env = (env_report or {}).get("qualcomm") or {}
        rt_status = str(qcom_env.get("status") or ("detected" if status["geniexInstalled"] else "missing"))
        server_status = self.manager.get_server_status() if status["serverRunning"] else None
        loaded_model = None
        loaded_device = None
        load_state = "ready" if status["serverRunning"] else "idle"
        keepalive = self.keepalive_seconds

        if isinstance(server_status, dict):
            if isinstance(server_status.get("keepalive_seconds"), int):
                keepalive = int(server_status["keepalive_seconds"])
            models = server_status.get("models")
            if isinstance(models, list) and models:
                first = models[0] if isinstance(models[0], dict) else {}
                loaded_model = first.get("id") or None
                loaded_device = first.get("device") or None
                state_str = str(first.get("state") or "").lower()
                if state_str == "loading":
                    load_state = "loading"
        elif status["serverRunning"] and self.manager.is_loading_model():
            load_state = "loading"

        status.update(
            {
                "activeRuntime": self.runtime_id,
                "runtimeLabel": self.display_name,
                "runtimeStatus": rt_status,
                "runtimeReason": qcom_env.get("reason") or "",
                "externalServer": bool(status["serverRunning"] and not status["ownedByApp"]),
                "loadedModel": loaded_model,
                "loadedDevice": loaded_device,
                "loadState": load_state,
                "keepAliveSeconds": keepalive,
                "contextLength": self.context_override or 8192,
                "capabilities": self.capabilities().to_dict(),
            }
        )
        return status

    def ensure_started(
        self,
        *,
        app_origin: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        self.manager.ensure_started(
            app_origin=app_origin,
            keepalive_seconds=self.keepalive_seconds,
        )
        return self.get_status()

    def stop_owned(self) -> dict[str, Any]:
        self.manager.stop_owned()
        return self.get_status()

    def prepare_model(self, model: str, *, env_report: dict[str, Any] | None = None) -> dict[str, Any]:
        # GenieX serves multiple installed models dynamically without restarting `geniex serve`.
        return {"ready": True, "model": model, "switched": False}

    def list_installed_models(self) -> list[dict[str, Any]]:
        if not find_geniex_binary():
            return []
        models = geniex_list_installed_models()
        for item in models:
            item.setdefault("source", "geniex")
            item.setdefault("managed", True)
        return models

    def remove_model(self, target: str, *, allow_whole_model: bool = False) -> dict[str, Any]:
        res = geniex_remove_model_variant(target, allow_whole_model=allow_whole_model)
        res["deletedFiles"] = True
        return res

    def build_chat_request(
        self,
        *,
        model: str,
        api_messages: list[dict[str, object]],
        enable_think: bool,
        max_tokens: int,
        context_tokens: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": model,
            "messages": api_messages,
            "stream": True,
            "stream_options": {"include_usage": True},
            "enable_think": bool(enable_think),
            "max_tokens": max_tokens,
        }
        if self._is_gguf_model(model) and context_tokens and context_tokens > 0:
            payload["nctx"] = int(context_tokens)
        return {
            "baseUrl": self.manager.base_url,
            "payload": payload,
            "fallbackPayload": None,
        }

    def default_prompt_char_budget(self, env_report: dict[str, Any] | None = None) -> int:
        return DEFAULT_PROMPT_CHAR_BUDGET

    def effective_context_tokens(
        self,
        env_report: dict[str, Any] | None = None,
        *,
        model: str | None = None,
    ) -> int:
        # QAIRT AI Hub bundles use a static 4096 context; llama_cpp GGUFs accept per-request nctx.
        if model and self._is_gguf_model(model):
            return int(self.context_override or 8192)
        return 4096
