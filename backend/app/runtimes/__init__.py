"""Runtime adapter package for genie_chat_x."""

from app.runtimes.base import RuntimeAdapter, RuntimeCapabilities, validate_loopback_base_url
from app.runtimes.geniex_adapter import GenieXAdapter
from app.runtimes.llamacpp_adapter import GgufModelStore, LlamaCppAdapter, read_gguf_metadata
from app.runtimes.registry import RuntimeConfigStore, RuntimeRegistry, suggest_replacement_model

__all__ = [
    "GenieXAdapter",
    "GgufModelStore",
    "LlamaCppAdapter",
    "RuntimeAdapter",
    "RuntimeCapabilities",
    "RuntimeConfigStore",
    "RuntimeRegistry",
    "read_gguf_metadata",
    "suggest_replacement_model",
    "validate_loopback_base_url",
]
