"""Runtime adapter package for genie_chat_x."""

from app.runtimes.base import RuntimeAdapter, RuntimeCapabilities, validate_loopback_base_url
from app.runtimes.geniex_adapter import GenieXAdapter
from app.runtimes.llamacpp_adapter import (
    GgufModelStore,
    LlamaCppAdapter,
    inspect_hf_cache_entry,
    list_hf_cached_models,
    parse_llama_cache_list,
    read_gguf_metadata,
    remove_hf_cached_model,
)
from app.runtimes.profiles import ModelProfileStore, load_builtin_presets, match_builtin_preset
from app.runtimes.registry import RuntimeConfigStore, RuntimeRegistry, suggest_replacement_model

__all__ = [
    "GenieXAdapter",
    "GgufModelStore",
    "LlamaCppAdapter",
    "ModelProfileStore",
    "RuntimeAdapter",
    "RuntimeCapabilities",
    "RuntimeConfigStore",
    "RuntimeRegistry",
    "inspect_hf_cache_entry",
    "list_hf_cached_models",
    "load_builtin_presets",
    "match_builtin_preset",
    "parse_llama_cache_list",
    "read_gguf_metadata",
    "remove_hf_cached_model",
    "suggest_replacement_model",
    "validate_loopback_base_url",
]
