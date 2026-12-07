"""Qualcomm GenieX runtime adapter preserving all existing ARM64 behavior."""

from __future__ import annotations

from typing import Any

from app.api.chat import DEFAULT_PROMPT_CHAR_BUDGET
from app.api.geniex import GenieXManager, find_geniex_binary
from app.api.models import list_installed_models as geniex_list_installed_models
from app.api.models import remove_model_variant as geniex_remove_model_variant
from app.runtimes.base import RuntimeAdapter, RuntimeCapabilities


class GenieXAdapter(RuntimeAdapter):
    """Thin adapter wrapping GenieXManager and GenieX CLI model operations."""

    runtime_id = "geniex"
    display_name = "Qualcomm GenieX (NPU / Adreno)"

    def __init__(self, manager: GenieXManager | None = None) -> None:
        self.manager = manager or GenieXManager()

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
            supportsContextOverride=False,
        )

    def get_status(self, env_report: dict[str, Any] | None = None) -> dict[str, Any]:
        status = self.manager.get_status()
        qcom_env = (env_report or {}).get("qualcomm") or {}
        rt_status = str(qcom_env.get("status") or ("detected" if status["geniexInstalled"] else "missing"))
        status.update(
            {
                "activeRuntime": self.runtime_id,
                "runtimeLabel": self.display_name,
                "runtimeStatus": rt_status,
                "runtimeReason": qcom_env.get("reason") or "",
                "externalServer": bool(status["serverRunning"] and not status["ownedByApp"]),
                "loadedModel": None,
                "loadState": "ready" if status["serverRunning"] else "idle",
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
        self.manager.ensure_started(app_origin=app_origin)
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
        api_messages: list[dict[str, str]],
        enable_think: bool,
        max_tokens: int,
    ) -> dict[str, Any]:
        return {
            "baseUrl": self.manager.base_url,
            "payload": {
                "model": model,
                "messages": api_messages,
                "stream": True,
                "enable_think": bool(enable_think),
                "max_tokens": max_tokens,
            },
            "fallbackPayload": None,
        }

    def default_prompt_char_budget(self, env_report: dict[str, Any] | None = None) -> int:
        return DEFAULT_PROMPT_CHAR_BUDGET

    def effective_context_tokens(self, env_report: dict[str, Any] | None = None) -> int:
        # Qualcomm AI Hub models use a static compiled context length (typically 4096).
        return 4096
