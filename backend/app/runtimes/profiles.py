"""Per-model configuration profiles, built-in family presets, validation, and resolution."""

from __future__ import annotations

import fnmatch
import json
import re
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.environment import app_data_dir

BUILTIN_PRESETS_PATH = Path(__file__).resolve().with_name("builtin_profiles.json")
# Highest token count a setting may name; the model and llama serve set the real limit at load time.
MAX_TOKENS_SETTING = 16_777_216
PROFILE_TOP_KEYS = ("systemPrompt", "contextSize", "maxTokens", "sampling", "think", "llama", "geniex")
SAMPLER_KEYS = ("temperature", "top_p", "top_k", "min_p", "repeat_penalty", "presence_penalty")
THINK_KEYS = ("supported", "defaultEnabled", "reasoningBudget", "reasoningEffort", "thinkSampling")
# The levels `llama serve --reasoning-effort` names; "default" keeps the model's own.
REASONING_EFFORTS = ("default", "minimal", "low", "medium", "high", "xhigh", "max")
LLAMA_KEYS = (
    "gpuLayers", "flashAttn", "kvCacheTypeK", "kvCacheTypeV", "noKvOffload", "drafter",
    "moeMode", "moeCacheMib", "nCpuMoe",
    "parallel", "cacheRam", "cpuShare", "idleSleep", "extraOptions",
)
# Profile key -> (llama option, whole number, lowest, highest).
LLAMA_SERVER_KEYS = {
    "parallel": ("parallel", True, 1, 64),
    "cacheRam": ("cache-ram", True, -1, 1_048_576),
    "moeCacheMib": ("moe-cache-mib", True, 0, 65_536),
    "nCpuMoe": ("n-cpu-moe", True, 0, 512),
    "cpuShare": ("moe-cache-cpu-share", False, 0.0, 1.0),
    "idleSleep": ("sleep-idle-seconds", True, 1, 86_400),
}
_MOE_MODE_VALUES = {"auto", "gpu", "cpu_experts"}
# GenieX settings sent with each request; the names are GenieX's own.
GENIEX_CHOICES = {
    "compute": ("npu", "gpu", "cpu", "hybrid"),
    "powerMode": (
        "low_power_saver", "power_saver", "high_power_saver", "low_balanced", "balanced",
        "high_performance", "sustained_high_performance", "burst",
    ),
}
# The app decides these when it starts `geniex serve`.
GENIEX_APP_OPTIONS = frozenset({"host", "origins", "keepalive", "https", "certfile", "keyfile", "data-dir", "help", "version"})
# The app decides where the server listens, which model it serves, who may call it and where it logs.
_APP_OPTIONS = frozenset({
    "host", "port", "reuse-port", "path", "api-prefix", "api-key", "api-key-file", "ssl-key-file", "ssl-cert-file",
    "cors-origins", "cors-methods", "cors-headers", "cors-credentials", "offline",
    "model", "m", "model-url", "mu", "docker-repo", "dr", "hf", "hfr", "hf-repo", "hff", "hf-file", "hft", "hf-token",
    "a", "alias", "tags", "models-preset", "models-dir", "models-max", "models-autoload", "load-on-startup",
    "stop-timeout", "dedup-cache-models", "log-file", "log-disable",
})
# Options that let the model act on this PC or reach other programs.
RISKY_OPTIONS = frozenset({
    "tools", "tools-runtime", "agent", "mcp-servers-config", "mcp-servers-json",
    "ui-mcp-proxy", "webui-mcp-proxy", "ui-mcp-proxy-allow-private-urls",
})
_OPTION_LINE = re.compile(r"^--([a-z0-9][a-z0-9-]+)(?:[ =]\s*(.*))?$")


def parse_extra_options(text: str, app_options: frozenset[str] = _APP_OPTIONS) -> list[tuple[str, str]]:
    """(name, value) for each `--name value` line of an extra options box."""
    options: list[tuple[str, str]] = []
    for line in str(text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        match = _OPTION_LINE.match(line)
        if not match:
            raise ValueError(f"Write one option per line in its long form, like '--threads 8'. Not understood: {line}")
        name, value = match.group(1), (match.group(2) or "").strip()
        if name in app_options or name.removeprefix("no-") in app_options:
            raise ValueError(f"--{name} is set by the app and cannot be changed here.")
        if len(value) > 1 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        if " #" in value or " ;" in value or value.startswith(("#", ";")):
            raise ValueError(f"--{name}: llama cannot read a value containing ' #' or ' ;'.")
        options.append((name, value or "true"))
    return options

_SAMPLER_BOUNDS: dict[str, tuple[type[int | float], float, float]] = {
    "temperature": (float, 0.0, 2.0),
    "top_p": (float, 0.0, 1.0),
    "top_k": (int, 0, 500),
    "min_p": (float, 0.0, 1.0),
    "repeat_penalty": (float, 0.5, 2.0),
    "presence_penalty": (float, -2.0, 2.0),
}
_FLASH_ATTN_VALUES = {"auto", "on", "off"}
_KV_CACHE_VALUES = {"f16", "q8_0"}


def split_model_key(model_id: str) -> tuple[str, str | None]:
    """Return (base_repo, variant_or_none) trimmed from a model identifier."""
    clean = (model_id or "").strip()
    if not clean:
        return "", None
    if ":" in clean:
        base, var = clean.rsplit(":", 1)
        base_clean = base.strip()
        var_clean = var.strip()
        if var_clean:
            return base_clean, f"{base_clean}:{var_clean}"
        return base_clean, None
    return clean, None


def _deep_merge_non_null(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(base))
    for k, v in overlay.items():
        if isinstance(v, dict):
            existing = out.get(k)
            out[k] = _deep_merge_non_null(existing if isinstance(existing, dict) else {}, v)
        elif v is not None:
            out[k] = v
    return out


def _apply_profile_patch(existing: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = json.loads(json.dumps(existing))
    for k, v in patch.items():
        if v is None:
            out.pop(k, None)
        elif isinstance(v, dict):
            sub = out.get(k)
            merged = _apply_profile_patch(sub if isinstance(sub, dict) else {}, v)
            if merged:
                out[k] = merged
            else:
                out.pop(k, None)
        else:
            out[k] = v
    return out


def _validate_num_bound(
    name: str,
    raw: object,
    *,
    is_int: bool,
    low: float,
    high: float,
) -> int | float | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool):
        raise ValueError(f"{name} must be a number between {low} and {high}.")
    try:
        val = int(raw) if is_int else float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number between {low} and {high}.") from exc
    if is_int and isinstance(raw, float) and not raw.is_integer():
        raise ValueError(f"{name} must be an integer between {int(low)} and {int(high)}.")
    if val < low or val > high:
        raise ValueError(f"{name} must be between {low} and {high}.")
    return val


def _validate_sampling_dict(raw: object, *, prefix: str = "sampling") -> dict[str, Any] | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{prefix} must be an object.")
    cleaned: dict[str, Any] = {}
    for key, val in raw.items():
        if key not in _SAMPLER_BOUNDS:
            raise ValueError(f"Unsupported {prefix} field '{key}'.")
        num_cls, low, high = _SAMPLER_BOUNDS[key]
        cleaned[key] = _validate_num_bound(
            f"{prefix}.{key}",
            val,
            is_int=(num_cls is int),
            low=low,
            high=high,
        )
    return cleaned


def validate_llama_kv_compatibility(llama_cfg: dict[str, Any] | None) -> None:
    """Reject incompatible Flash Attention and KV-cache quantization combinations."""
    if not isinstance(llama_cfg, dict):
        return
    flash = llama_cfg.get("flashAttn")
    kv_v = llama_cfg.get("kvCacheTypeV")
    if kv_v == "q8_0" and flash == "off":
        raise ValueError("KV cache V quantization (q8_0) requires Flash Attention; cannot combine kvCacheTypeV='q8_0' with flashAttn='off'.")


def validate_profile_patch(raw: object) -> dict[str, Any]:
    """Validate and normalize a user profile patch, rejecting out-of-scope or out-of-range fields."""
    if not isinstance(raw, dict):
        raise ValueError("Profile payload must be an object.")
    cleaned: dict[str, Any] = {}
    for key, val in raw.items():
        if key not in PROFILE_TOP_KEYS:
            raise ValueError(f"Unsupported profile field '{key}'.")
        if key == "systemPrompt":
            if val is None or (isinstance(val, str) and not val.strip()):
                cleaned["systemPrompt"] = None
            elif not isinstance(val, str):
                raise ValueError("systemPrompt must be a string.")
            else:
                text = val.strip()
                if len(text) > 4000:
                    raise ValueError("systemPrompt cannot exceed 4000 characters.")
                cleaned["systemPrompt"] = text
        elif key == "contextSize":
            cleaned["contextSize"] = _validate_num_bound("contextSize", val, is_int=True, low=1024, high=MAX_TOKENS_SETTING)
        elif key == "maxTokens":
            cleaned["maxTokens"] = _validate_num_bound("maxTokens", val, is_int=True, low=128, high=MAX_TOKENS_SETTING)
        elif key == "sampling":
            cleaned["sampling"] = _validate_sampling_dict(val, prefix="sampling")
        elif key == "think":
            if val is None:
                cleaned["think"] = None
            elif not isinstance(val, dict):
                raise ValueError("think must be an object.")
            else:
                t_clean: dict[str, Any] = {}
                for tkey, tval in val.items():
                    if tkey not in THINK_KEYS:
                        raise ValueError(f"Unsupported think field '{tkey}'.")
                    if tkey in ("supported", "defaultEnabled"):
                        if tval is None or tval == "":
                            t_clean[tkey] = None
                        elif isinstance(tval, bool):
                            t_clean[tkey] = tval
                        else:
                            raise ValueError(f"think.{tkey} must be a boolean or null.")
                    elif tkey == "reasoningBudget":
                        t_clean["reasoningBudget"] = _validate_num_bound(
                            "think.reasoningBudget",
                            tval,
                            is_int=True,
                            low=-1,
                            high=MAX_TOKENS_SETTING,
                        )
                    elif tkey == "reasoningEffort":
                        if tval not in (None, "", *REASONING_EFFORTS):
                            raise ValueError(f"think.reasoningEffort must be one of: {', '.join(REASONING_EFFORTS)}.")
                        t_clean["reasoningEffort"] = tval or None
                    elif tkey == "thinkSampling":
                        t_clean["thinkSampling"] = _validate_sampling_dict(tval, prefix="think.thinkSampling")
                cleaned["think"] = t_clean
        elif key == "llama":
            if val is None:
                cleaned["llama"] = None
            elif not isinstance(val, dict):
                raise ValueError("llama must be an object.")
            else:
                l_clean: dict[str, Any] = {}
                for lkey, lval in val.items():
                    if lkey not in LLAMA_KEYS:
                        raise ValueError(f"Unsupported llama field '{lkey}'.")
                    if lkey == "drafter":
                        if lval not in (None, "auto", "off", "built-in", "ngram-simple"):
                            from app.api.drafters import ModelActionError, parse_id

                            try:
                                parse_id(str(lval))
                            except ModelActionError as exc:
                                raise ValueError(str(exc)) from exc
                        l_clean["drafter"] = None if lval == "auto" else lval
                        continue
                    if lkey == "moeMode":
                        if lval is None or lval == "":
                            l_clean["moeMode"] = None
                        elif str(lval).lower() in _MOE_MODE_VALUES:
                            mode = str(lval).lower()
                            l_clean["moeMode"] = None if mode == "auto" else mode
                        else:
                            raise ValueError("llama.moeMode must be 'auto', 'gpu', or 'cpu_experts'.")
                        continue
                    if lkey == "noKvOffload":
                        if lval not in (None, True, False):
                            raise ValueError("llama.noKvOffload must be true, false or null.")
                        l_clean[lkey] = None if lval is None else bool(lval)
                        continue
                    if lkey in LLAMA_SERVER_KEYS:
                        _, whole, low, high = LLAMA_SERVER_KEYS[lkey]
                        l_clean[lkey] = None if lval is None else _validate_num_bound(
                            f"llama.{lkey}", lval, is_int=whole, low=low, high=high
                        )
                        continue
                    if lkey == "extraOptions":
                        if lval is not None and (not isinstance(lval, str) or len(lval) > 2000):
                            raise ValueError("llama.extraOptions must be text of at most 2000 characters.")
                        parse_extra_options(lval or "")
                        l_clean[lkey] = (lval or "").strip() or None
                        continue
                    if lkey == "gpuLayers":
                        l_clean["gpuLayers"] = _validate_num_bound("llama.gpuLayers", lval, is_int=True, low=0, high=999)
                    elif lkey == "flashAttn":
                        if lval is None or lval == "":
                            l_clean["flashAttn"] = None
                        elif str(lval).lower() in _FLASH_ATTN_VALUES:
                            l_clean["flashAttn"] = str(lval).lower()
                        else:
                            raise ValueError("llama.flashAttn must be 'auto', 'on', or 'off'.")
                    elif lkey in ("kvCacheTypeK", "kvCacheTypeV"):
                        if lval is None or lval == "":
                            l_clean[lkey] = None
                        elif str(lval).lower() in _KV_CACHE_VALUES:
                            l_clean[lkey] = str(lval).lower()
                        else:
                            raise ValueError(f"llama.{lkey} must be 'f16' or 'q8_0'.")
                validate_llama_kv_compatibility(l_clean)
                cleaned["llama"] = l_clean
        elif key == "geniex":
            if val is not None and not isinstance(val, dict):
                raise ValueError("geniex must be an object.")
            for gkey, gval in (val or {}).items():
                if gkey not in GENIEX_CHOICES:
                    raise ValueError(f"Unsupported geniex field '{gkey}'.")
                if gval not in (None, *GENIEX_CHOICES[gkey]):
                    raise ValueError(f"geniex.{gkey} must be one of: {', '.join(GENIEX_CHOICES[gkey])}.")
            cleaned["geniex"] = val
    return cleaned


@lru_cache(maxsize=1)
def load_builtin_presets() -> dict[str, dict[str, Any]]:
    """Load read-only built-in model family presets shipped with the application."""
    if not BUILTIN_PRESETS_PATH.is_file():
        return {}
    raw = json.loads(BUILTIN_PRESETS_PATH.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for pid, spec in raw.items():
        if isinstance(pid, str) and isinstance(spec, dict):
            out[pid] = spec
    return out


def _pattern_specificity(pattern: str) -> tuple[int, int, int]:
    wildcards = pattern.count("*") + pattern.count("?")
    literals = len(pattern) - wildcards
    return (literals, -wildcards, len(pattern))


def match_builtin_preset(
    model_id: str,
    presets: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Match the most specific built-in preset against a model name (deterministic tie-break)."""
    base_repo, _ = split_model_key(model_id)
    target = (base_repo or model_id or "").strip().lower()
    if not target:
        return None
    source_presets = presets if presets is not None else load_builtin_presets()
    best: tuple[tuple[int, int, int], str, dict[str, Any]] | None = None
    for pid, spec in sorted(source_presets.items()):
        patterns = spec.get("match") or []
        if not isinstance(patterns, list):
            continue
        for pat in patterns:
            pat_s = str(pat or "").strip().lower()
            if not pat_s or not fnmatch.fnmatchcase(target, pat_s):
                continue
            score = _pattern_specificity(pat_s)
            if best is None or score > best[0] or (score == best[0] and pid < best[1]):
                best = (score, pid, spec)
    if best is None:
        return None
    _, pid, spec = best
    profile_part = {k: json.loads(json.dumps(spec[k])) for k in PROFILE_TOP_KEYS if k in spec}
    return {
        "id": pid,
        "name": str(spec.get("name") or pid),
        "sourceUrl": str(spec.get("sourceUrl") or ""),
        "profile": profile_part,
    }


def _find_profile_case_insensitive(profiles: dict[str, dict[str, Any]], key: str) -> tuple[str | None, dict[str, Any] | None]:
    if not key:
        return None, None
    if key in profiles:
        return key, profiles[key]
    low = key.lower()
    for stored_key, val in profiles.items():
        if stored_key.lower() == low:
            return stored_key, val
    return None, None


class ModelProfileStore:
    """Thread-safe atomic JSON store for `%LOCALAPPDATA%/GenieChatX/model_profiles.json`."""

    def __init__(
        self,
        path: Path | None = None,
        *,
        builtin_presets: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self.path = path or (app_data_dir() / "model_profiles.json")
        self._lock = threading.Lock()
        self._builtin_presets = builtin_presets

    def _read_raw_unlocked(self) -> dict[str, Any]:
        data: dict[str, Any] = {"useBuiltinPresets": True, "profiles": {}}
        if not self.path.is_file():
            return data
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return data
        if not isinstance(loaded, dict):
            return data
        if isinstance(loaded.get("useBuiltinPresets"), bool):
            data["useBuiltinPresets"] = loaded["useBuiltinPresets"]
        raw_profiles = loaded.get("profiles")
        if isinstance(raw_profiles, dict):
            clean_profiles: dict[str, dict[str, Any]] = {}
            for k, v in raw_profiles.items():
                if not isinstance(k, str) or not isinstance(v, dict) or "*" in k or "?" in k:
                    continue
                try:
                    cleaned = _apply_profile_patch({}, validate_profile_patch(v))
                except ValueError:
                    continue
                if cleaned:
                    clean_profiles[k.strip()] = cleaned
            data["profiles"] = clean_profiles
        return data

    def _write_raw_unlocked(self, data: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.path)

    def get_all(self) -> dict[str, Any]:
        with self._lock:
            state = self._read_raw_unlocked()
        presets = self._builtin_presets if self._builtin_presets is not None else load_builtin_presets()
        return {
            "useBuiltinPresets": state["useBuiltinPresets"],
            "builtinPresets": json.loads(json.dumps(presets)),
            "userProfiles": json.loads(json.dumps(state["profiles"])),
        }

    def set_use_builtin_presets(self, enabled: bool) -> dict[str, Any]:
        if not isinstance(enabled, bool):
            raise ValueError("useBuiltinPresets must be a boolean.")
        with self._lock:
            state = self._read_raw_unlocked()
            state["useBuiltinPresets"] = enabled
            self._write_raw_unlocked(state)
        return self.get_all()

    def _resolve_from_state(self, state: dict[str, Any], model_id: str) -> dict[str, Any]:
        base_repo, variant_key = split_model_key(model_id)
        presets = self._builtin_presets if self._builtin_presets is not None else load_builtin_presets()
        preset = match_builtin_preset(base_repo or model_id, presets) if state["useBuiltinPresets"] else None

        user_profiles = state["profiles"]
        base_stored_key, base_raw = _find_profile_case_insensitive(user_profiles, base_repo)
        var_stored_key, var_raw = (
            _find_profile_case_insensitive(user_profiles, variant_key)
            if variant_key
            else (None, None)
        )

        effective: dict[str, Any] = {}
        sources: list[dict[str, str]] = []
        if preset:
            effective = _deep_merge_non_null(effective, preset["profile"])
            sources.append({"kind": "preset", "id": preset["id"], "name": preset["name"]})
        if base_raw:
            effective = _deep_merge_non_null(effective, base_raw)
            sources.append({"kind": "base", "key": str(base_stored_key)})
        if var_raw:
            effective = _deep_merge_non_null(effective, var_raw)
            sources.append({"kind": "variant", "key": str(var_stored_key)})

        return {
            "model": (model_id or "").strip(),
            "baseRepo": base_repo,
            "variantKey": variant_key,
            "useBuiltinPresets": state["useBuiltinPresets"],
            "preset": (
                {
                    "id": preset["id"],
                    "name": preset["name"],
                    "sourceUrl": preset["sourceUrl"],
                    "profile": json.loads(json.dumps(preset["profile"])),
                }
                if preset
                else None
            ),
            "baseProfile": json.loads(json.dumps(base_raw)) if base_raw else None,
            "variantProfile": json.loads(json.dumps(var_raw)) if var_raw else None,
            "hasBaseCustom": bool(base_raw),
            "hasVariantCustom": bool(var_raw),
            "hasCustom": bool(base_raw or var_raw),
            "effective": effective,
            "sources": sources,
        }

    def resolve(self, model_id: str) -> dict[str, Any]:
        with self._lock:
            state = self._read_raw_unlocked()
        return self._resolve_from_state(state, model_id)

    def summarize(self, model_id: str) -> dict[str, Any]:
        resolved = self.resolve(model_id)
        preset = resolved["preset"] or {}
        eff = resolved["effective"] or {}
        think = eff.get("think") if isinstance(eff.get("think"), dict) else {}
        return {
            "presetId": preset.get("id"),
            "presetName": preset.get("name"),
            "sourceUrl": preset.get("sourceUrl"),
            "hasBaseCustom": resolved["hasBaseCustom"],
            "hasVariantCustom": resolved["hasVariantCustom"],
            "hasCustom": resolved["hasCustom"],
            "thinkSupported": think.get("supported") if "supported" in think else None,
            "thinkDefaultEnabled": bool(think.get("defaultEnabled")) if "defaultEnabled" in think else False,
        }

    def upsert_profile(self, key: str, patch: dict[str, Any]) -> dict[str, Any]:
        clean_key = (key or "").strip()
        if not clean_key:
            raise ValueError("Profile key cannot be empty.")
        if "*" in clean_key or "?" in clean_key:
            raise ValueError("Wildcard patterns are not allowed in user profile keys; specify a model repo or repo:variant.")
        validated = validate_profile_patch(patch)

        with self._lock:
            state = self._read_raw_unlocked()
            stored_key, existing = _find_profile_case_insensitive(state["profiles"], clean_key)
            target_key = stored_key or clean_key
            updated = _apply_profile_patch(existing or {}, validated)
            if updated:
                state["profiles"][target_key] = updated
            else:
                state["profiles"].pop(target_key, None)

            # Validate resulting merged llama compatibility across preset + base + variant.
            resolved = self._resolve_from_state(state, target_key)
            eff_llama = (resolved["effective"] or {}).get("llama")
            validate_llama_kv_compatibility(eff_llama)

            self._write_raw_unlocked(state)
            return self._resolve_from_state(state, target_key)

    def reset_variant(self, target: str) -> dict[str, Any]:
        clean = (target or "").strip()
        base_repo, variant_key = split_model_key(clean)
        if not variant_key:
            raise ValueError("Variant reset requires an explicit '<model>:<precision>' identifier.")
        with self._lock:
            state = self._read_raw_unlocked()
            stored_key, _ = _find_profile_case_insensitive(state["profiles"], variant_key)
            removed = False
            if stored_key:
                state["profiles"].pop(stored_key, None)
                removed = True
                self._write_raw_unlocked(state)
            resolved = self._resolve_from_state(state, clean)
        return {"removed": removed, "scope": "variant", "target": variant_key, "resolved": resolved}

    def reset_model(self, target: str) -> dict[str, Any]:
        clean = (target or "").strip()
        base_repo, _ = split_model_key(clean)
        if not base_repo:
            raise ValueError("Model target cannot be empty.")
        low_base = base_repo.lower()
        prefix = f"{low_base}:"
        with self._lock:
            state = self._read_raw_unlocked()
            to_delete = [
                k for k in state["profiles"]
                if k.lower() == low_base or k.lower().startswith(prefix)
            ]
            for k in to_delete:
                state["profiles"].pop(k, None)
            if to_delete:
                self._write_raw_unlocked(state)
            resolved = self._resolve_from_state(state, clean)
        return {
            "removed": len(to_delete) > 0,
            "removedKeys": sorted(to_delete),
            "scope": "model",
            "target": base_repo,
            "resolved": resolved,
        }
