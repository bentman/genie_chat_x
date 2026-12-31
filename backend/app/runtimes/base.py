"""Small runtime adapter interface and loopback URL guards."""

from __future__ import annotations

import urllib.parse
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any

from app.api.geniex import get_memory_info


def validate_loopback_base_url(raw_url: str, label: str = "Runtime URL") -> str:
    """Validate that a runtime base URL targets local loopback (127.0.0.1 or localhost) only."""
    clean = (raw_url or "").strip().rstrip("/")
    parsed = urllib.parse.urlsplit(clean)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "http" or host not in {"127.0.0.1", "localhost"} or not parsed.port:
        raise ValueError(f"{label} must be a loopback http://127.0.0.1:<port> or http://localhost:<port> URL.")
    return clean


@dataclass(frozen=True)
class RuntimeCapabilities:
    """Capabilities exposed by a runtime adapter so UI and routes stay declarative."""

    supportsAihub: bool
    supportsHfGguf: bool
    supportsLocalImport: bool
    supportsLocalLink: bool
    supportsMultiModel: bool
    supportsThink: bool
    supportsGpuOffload: bool
    supportsContextOverride: bool
    supportsVision: bool = True

    def to_dict(self) -> dict[str, bool]:
        return asdict(self)


class RuntimeAdapter(ABC):
    """Minimal common interface for GenieX and llama.cpp runtime adapters."""

    runtime_id: str
    display_name: str

    @abstractmethod
    def capabilities(self) -> RuntimeCapabilities:
        """Return feature capabilities for this runtime."""

    @abstractmethod
    def get_status(self, env_report: dict[str, Any] | None = None) -> dict[str, Any]:
        """Return runtime availability, server running state, loaded model, and hardware telemetry."""

    def memory_without_model(self, env_report: dict[str, Any] | None = None) -> dict[str, int]:
        """Free RAM as it is with no model loaded, since a new model replaces the loaded one."""
        return get_memory_info()

    @abstractmethod
    def ensure_started(
        self,
        *,
        app_origin: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Ensure runtime server is ready (only managing app-owned processes)."""

    @abstractmethod
    def stop_owned(self) -> dict[str, Any]:
        """Stop runtime process only if spawned by this app."""

    @abstractmethod
    def prepare_model(
        self,
        model: str,
        *,
        env_report: dict[str, Any] | None = None,
        profile: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Ensure the requested model is loaded and ready for chat."""

    @abstractmethod
    def list_installed_models(self) -> list[dict[str, Any]]:
        """Return installed models formatted consistently for the UI."""

    @abstractmethod
    def remove_model(self, target: str, *, allow_whole_model: bool = False) -> dict[str, Any]:
        """Remove a specific `<model>:<precision>` variant cleanly."""

    @abstractmethod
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
        """Return chat completions URL, primary JSON payload, optional fallbacks, and disclosures."""

    @abstractmethod
    def default_prompt_char_budget(self, env_report: dict[str, Any] | None = None) -> int:
        """Return safe prompt char budget for context budgeting."""

    @abstractmethod
    def effective_context_tokens(
        self,
        env_report: dict[str, Any] | None = None,
        *,
        model: str | None = None,
        profile: dict[str, Any] | None = None,
    ) -> int:
        """Return the runtime's effective allocated context window in tokens."""

    def supports_vision(self, model: str) -> bool | None:
        """Return True if model supports images, False if text-only, None if unknown."""
        return None

    @staticmethod
    def resolve_think_and_sampling(
        enable_think: bool,
        profile: dict[str, Any] | None,
        *,
        unsupported_message: str,
    ) -> tuple[bool, dict[str, Any], list[str]]:
        """Resolve effective think state, merged sampling overrides, and any unsupported-think disclosure."""
        disclosures: list[str] = []
        think_cfg = profile.get("think") if isinstance(profile, dict) and isinstance(profile.get("think"), dict) else {}
        if think_cfg.get("supported") is False:
            eff_think = False
            if enable_think:
                disclosures.append(unsupported_message)
        else:
            eff_think = bool(enable_think)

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
        return eff_think, active_sampling, disclosures
