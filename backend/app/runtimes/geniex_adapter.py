"""Qualcomm GenieX runtime adapter for Snapdragon X (ARM64)."""

from __future__ import annotations

import functools
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from app.api import drafters
from app.api.chat import DEFAULT_PROMPT_CHAR_BUDGET
from app.api.geniex import DEFAULT_KEEPALIVE_SECONDS, GenieXManager, find_geniex_binary, get_memory_info
from app.api.model_catalog import GENIEX_SHARED_EMBEDDING_BYTES, chat_context_for_memory, estimate_llama_fit
from app.api.models import ModelActionError
from app.api.models import list_installed_models as geniex_list_installed_models
from app.api.models import remove_model_variant as geniex_remove_model_variant
from app.environment import llama_hf_cache_dir
from app.runtimes.base import RuntimeAdapter, RuntimeCapabilities
from app.runtimes.llamacpp_store import read_gguf_metadata

GENIEX_SUPPORTED_SAMPLERS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repetition_penalty",
    "presence_penalty",
)
_GENIEX_SAMPLER_WIRE_MAP = {
    "repeat_penalty": "repetition_penalty",
}
_OPENAI_CORE_SAMPLERS = ("temperature", "top_p", "presence_penalty")
UNREPORTED_GGUF_CONTEXT = 8192  # used when a GGUF does not say how much context it holds


def geniex_projector_bytes(name: str) -> int:
    """Size of the vision projector GenieX loads with a model; 0 for text-only models."""
    data_dir = Path(os.environ.get("GENIEX_DATADIR") or Path.home() / ".cache" / "geniex")
    sizes = [f.stat().st_size for f in (data_dir / "models" / name).glob("*.gguf") if "mmproj" in f.name.lower()]
    return max(sizes, default=0)


def geniex_gguf_file(name: str, precision: str) -> Path | None:
    """The GGUF weights GenieX keeps for one installed model and precision."""
    data_dir = Path(os.environ.get("GENIEX_DATADIR") or Path.home() / ".cache" / "geniex")
    files = [f for f in sorted((data_dir / "models" / name).glob("*.gguf")) if "mmproj" not in f.name.lower()]
    return next((f for f in files if precision.lower() in f.name.lower()), None)


@functools.lru_cache(maxsize=64)
def _shares_embedding(path: Path, size: int, mtime_ns: int) -> bool:
    """True when a GGUF has no output layer of its own, so the input embedding is used twice."""
    with path.open("rb") as fh:  # the list of tensors comes right after the metadata
        return b"\x0d\0\0\0\0\0\0\0output.weight" not in fh.read(64 * 1024**2)


def geniex_load_bytes(path: Path, name: str, model_type: str) -> int:
    """Memory GenieX needs for a model's weights, and for its vision projector if it runs the model with vision."""
    st = path.stat()
    size = st.st_size + (GENIEX_SHARED_EMBEDDING_BYTES if _shares_embedding(path, st.st_size, st.st_mtime_ns) else 0)
    return size + (geniex_projector_bytes(name) if model_type.lower() != "llm" else 0)


def _parse_swagger_yaml_samplers(yaml_text: str) -> tuple[str, ...]:
    """Extract supported wire sampler keys from GenieX /docs/swagger.yaml ChatCompletionRequest."""
    in_chat_req = False
    base_indent = 0
    in_props = False
    props_indent = 0
    field_indent: int | None = None
    found: set[str] = set()
    allowed = set(GENIEX_SUPPORTED_SAMPLERS)

    for raw_line in (yaml_text or "").splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw_line) - len(raw_line.lstrip(" "))
        if not in_chat_req:
            if stripped == "ChatCompletionRequest:":
                in_chat_req = True
                base_indent = indent
            continue
        if indent <= base_indent:
            break
        if not in_props:
            if stripped == "properties:" and indent > base_indent:
                in_props = True
                props_indent = indent
                field_indent = None
            continue
        if indent <= props_indent:
            in_props = False
            continue
        if field_indent is None:
            field_indent = indent
        if indent == field_indent and ":" in stripped:
            key = stripped.split(":", 1)[0].strip()
            if key in allowed:
                found.add(key)

    return tuple(k for k in GENIEX_SUPPORTED_SAMPLERS if k in found)


class GenieXAdapter(RuntimeAdapter):
    """Thin adapter wrapping GenieXManager and GenieX CLI model operations."""

    runtime_id = "geniex"
    display_name = "Qualcomm-NPU (GenieX)"

    def __init__(
        self,
        manager: GenieXManager | None = None,
        *,
        context_override: int | None = None,
        keepalive_seconds: int = DEFAULT_KEEPALIVE_SECONDS,
        extra_options: str = "",
        hf_cache_dir: Path | None = None,
    ) -> None:
        self.manager = manager or GenieXManager()
        self.context_override = context_override
        self.keepalive_seconds = keepalive_seconds
        self.extra_options = extra_options
        # Drafters are kept in the same place as with llama.cpp; GenieX is given the file's path.
        self.hf_cache_dir = hf_cache_dir or llama_hf_cache_dir()
        self._supported_samplers_cache: tuple[str, ...] | None = None
        self._fitted_ctx: dict[str, int] = {}
        self._idle_memory: dict[str, int] | None = None  # last reading with no model loaded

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

    def drafter_entry(self, model: str) -> dict[str, Any] | None:
        """What the drafter search needs to know about a model; None when GenieX cannot draft for it."""
        return self._drafter_entry(model) if self._is_gguf_model(model) else None

    @staticmethod
    def _drafter_entry(model: str) -> dict[str, Any]:
        name = model.rsplit(":", 1)[0]
        return {"name": name, "source": "local" if name.startswith("local/") else "hf_cache"}

    def _select_drafter(
        self, model: str, profile: dict[str, Any] | None, is_gguf: bool
    ) -> tuple[dict[str, Any] | None, str | None]:
        choice = ((profile or {}).get("llama") or {}).get("drafter")
        if not is_gguf:
            unused = choice not in (None, drafters.AUTO, drafters.OFF)
            return None, "This model cannot use a drafter on GenieX, so replies run without it." if unused else None
        if choice in (None, "", drafters.AUTO):
            return None, None  # measured slower on the NPU and GPU, so a drafter here is the user's choice
        return drafters.selected(self._drafter_entry(model), self.hf_cache_dir, choice)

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

        # A server that is running but too busy to answer may have a model loaded, so it is not taken as idle.
        answered_empty = isinstance(server_status, dict) and server_status.get("models") == []
        if answered_empty or not (status["serverRunning"] or status["ownedByApp"]):
            self._idle_memory = get_memory_info()

        status.update(
            {
                "activeRuntime": self.runtime_id,
                "runtimeLabel": self.display_name,
                "runtimeStatus": rt_status,
                "runtimeReason": qcom_env.get("reason") or "",
                "externalServer": bool(status["serverRunning"] and not status["ownedByApp"]),
                "loadedModel": loaded_model,
                "loadedDevice": loaded_device,
                "loadedDrafter": None,
                "moeSplit": False,
                "moeCacheMib": 0,
                "loadState": load_state,
                "keepAliveSeconds": keepalive,
                "contextLength": self.context_override or self._fitted_ctx.get(str(loaded_model or "")) or UNREPORTED_GGUF_CONTEXT,
                "capabilities": self.capabilities().to_dict(),
            }
        )
        return status

    def memory_without_model(self, env_report: dict[str, Any] | None = None) -> dict[str, int]:
        self.get_status(env_report)  # takes a new reading when no model is loaded
        return self._idle_memory or get_memory_info()

    def ensure_started(
        self,
        *,
        app_origin: str | None = None,
        model: str | None = None,
    ) -> dict[str, Any]:
        self.manager.ensure_started(
            app_origin=app_origin,
            keepalive_seconds=self.keepalive_seconds,
            extra_options=self.extra_options,
        )
        return self.get_status()

    def stop_owned(self) -> dict[str, Any]:
        self.manager.stop_owned()
        return self.get_status()

    def _probe_supported_samplers(self) -> tuple[str, ...]:
        """Inspect GenieX /docs/swagger.yaml (or /openapi.json fallback), defaulting to GenieX v0.12.1 samplers."""
        if self._supported_samplers_cache is not None:
            return self._supported_samplers_cache
        supported: tuple[str, ...] = GENIEX_SUPPORTED_SAMPLERS

        swagger_req = urllib.request.Request(
            f"{self.manager.base_url}/docs/swagger.yaml",
            headers={"Accept": "application/yaml, text/yaml, text/plain, */*"},
        )
        probed_from_swagger = False
        try:
            with urllib.request.urlopen(swagger_req, timeout=0.6) as resp:
                if resp.status == 200:
                    parsed = _parse_swagger_yaml_samplers(resp.read().decode("utf-8", errors="replace"))
                    if parsed:
                        supported = parsed
                        probed_from_swagger = True
        except (urllib.error.URLError, TimeoutError, OSError):
            pass

        if not probed_from_swagger:
            req = urllib.request.Request(
                f"{self.manager.base_url}/openapi.json",
                headers={"Accept": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=0.6) as resp:
                    if resp.status == 200:
                        doc = json.loads(resp.read().decode("utf-8"))
                        schemas = ((doc.get("components") or {}).get("schemas") or {}) if isinstance(doc, dict) else {}
                        for schema in schemas.values():
                            props = schema.get("properties") if isinstance(schema, dict) else None
                            if isinstance(props, dict) and "messages" in props and "model" in props:
                                known = tuple(k for k in GENIEX_SUPPORTED_SAMPLERS if k in props)
                                if known:
                                    supported = known
                                break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError):
                pass

        self._supported_samplers_cache = supported
        return supported

    def prepare_model(
        self,
        model: str,
        *,
        env_report: dict[str, Any] | None = None,
        profile: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        # GenieX serves multiple installed models dynamically without restarting `geniex serve`.
        disclosures: list[str] = []
        is_gguf = self._is_gguf_model(model)
        if isinstance(profile, dict):
            llama_cfg = profile.get("llama") if isinstance(profile.get("llama"), dict) else {}
            ignored_llama = [
                k for k in ("gpuLayers", "flashAttn", "kvCacheTypeK", "kvCacheTypeV", "noKvOffload", "moeMode", "moeCacheMib", "nCpuMoe", "cpuShare")
                if llama_cfg.get(k) is not None
            ]
            if ignored_llama:
                disclosures.append(
                    "Qualcomm GenieX does not use llama.cpp launch settings ("
                    + ", ".join(ignored_llama)
                    + ")."
                )
            think_cfg = profile.get("think") if isinstance(profile.get("think"), dict) else {}
            for field in ("reasoningBudget", "reasoningEffort"):
                if think_cfg.get(field) is not None:
                    disclosures.append(f"Qualcomm GenieX does not support {field}; ignored.")
            if profile.get("contextSize") is not None and not is_gguf:
                disclosures.append(
                    f"QAIRT model '{model}' uses a fixed 4096 context on GenieX; profile contextSize ({profile['contextSize']}) applies only to GGUF models."
                )
            if (profile.get("geniex") or {}).get("compute") not in (None, "npu") and not is_gguf:
                disclosures.append("Qualcomm AI Hub models run on the NPU only; the 'Run on' setting was not used.")
        _, drafter_note = self._select_drafter(model, profile, is_gguf)
        if drafter_note:
            disclosures.append(drafter_note)
        has_prof_ctx = isinstance(profile, dict) and isinstance(profile.get("contextSize"), int) and profile["contextSize"] > 0
        if not has_prof_ctx and not self.context_override and is_gguf and model not in self._fitted_ctx:
            # Sized once per model, before it loads, so later requests keep the same context.
            self.get_status()  # takes a new memory reading when no model is loaded
            self._fitted_ctx[model] = self._fit_context(model, profile)
        return {"ready": True, "model": model, "switched": False, "disclosures": disclosures}

    def _fit_context(self, model: str, profile: dict[str, Any] | None = None) -> int:
        """The most of the model's own context that fits free memory (the NPU and GPU share system RAM)."""
        entry = self._find_cached_model(model) or {}
        precision = model.rsplit(":", 1)[1] if ":" in model else ""
        path = geniex_gguf_file(str(entry.get("name") or model), precision)
        meta = read_gguf_metadata(path) if path else {}
        model_max = meta.get("contextLength") if isinstance(meta.get("contextLength"), int) and meta["contextLength"] > 0 else None
        if not path or not model_max:
            return UNREPORTED_GGUF_CONTEXT
        # GenieX loads a vision model's projector, and any drafter, with the weights.
        size = geniex_load_bytes(path, str(entry.get("name") or model), str(entry.get("type") or ""))
        drafter, _ = self._select_drafter(model, profile, True)
        size += drafter["memoryBytes"] if drafter else 0
        # GenieX unloads the last model for this one, so its memory counts as free.
        memory = self._idle_memory or get_memory_info()

        def fit_at(context: int) -> dict[str, Any]:
            return estimate_llama_fit(
                size,
                runtime_id="llama-cpu",
                avail_phys_bytes=memory["availBytes"],
                total_phys_bytes=memory["totalBytes"],
                context_length=context,
                model_name=str(entry.get("name") or model),
                quant=precision,
                layer_count=meta.get("blockCount"),
                architecture=str(meta.get("architecture") or ""),
                head_count_kv=meta.get("headCountKv"),
                global_head_count_kv=meta.get("globalHeadCountKv"),
                slots=1,
                head_dim_k=meta.get("headDimK"),
                head_dim_v=meta.get("headDimV"),
                attention_layers=meta.get("attentionLayers"),
                geniex_compute=((profile or {}).get("geniex") or {}).get("compute") or "npu",
            )

        return chat_context_for_memory(int(model_max), fit_at)

    def list_installed_models(self) -> list[dict[str, Any]]:
        if not find_geniex_binary():
            return []
        models = [
            item
            for item in geniex_list_installed_models()
            if str(item.get("type") or "llm").strip().lower() in {"llm", "vlm"}
        ]
        for item in models:
            item.setdefault("source", "geniex")
            item.setdefault("managed", True)
            variants: dict[str, Any] = {}
            for prec in item.get("precisions") or []:
                path = geniex_gguf_file(str(item["name"]), str(prec))
                if path is not None:
                    variants[prec] = {
                        "id": f"{item['name']}:{prec}",
                        "sizeBytes": path.stat().st_size,
                        "loadBytes": geniex_load_bytes(path, str(item["name"]), str(item.get("type") or "")),
                        "ggufMeta": read_gguf_metadata(path),
                    }
            if variants:
                item["variants"] = variants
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
        profile: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        eff_think, raw_active, disclosures = self.resolve_think_and_sampling(
            enable_think,
            profile,
            unsupported_message="Thinking is unsupported for this model per profile; sent enable_think=false.",
        )

        supported_samplers = set(self._probe_supported_samplers())
        applied_sampling: dict[str, Any] = {}
        unsupported_samplers: list[str] = []
        for k, v in raw_active.items():
            wire_k = _GENIEX_SAMPLER_WIRE_MAP.get(k, k)
            if wire_k in supported_samplers:
                applied_sampling[wire_k] = v
            else:
                unsupported_samplers.append(k)
        if unsupported_samplers:
            disclosures.append(
                "GenieX does not support sampling parameter(s): "
                + ", ".join(unsupported_samplers)
                + "; omitted."
            )

        base_payload: dict[str, Any] = {
            "model": model,
            "messages": api_messages,
            "stream": True,
            "enable_think": eff_think,
            "max_tokens": max_tokens,
        }
        is_gguf = self._is_gguf_model(model)
        if is_gguf and context_tokens and context_tokens > 0:
            base_payload["nctx"] = int(context_tokens)
        geniex_cfg = (profile or {}).get("geniex") or {}
        if geniex_cfg.get("compute") and is_gguf:
            base_payload["compute"] = geniex_cfg["compute"]
        if geniex_cfg.get("powerMode"):
            base_payload["power_mode"] = geniex_cfg["powerMode"]
        if tools:
            base_payload["tools"] = tools

        payload: dict[str, Any] = {
            **base_payload,
            "stream_options": {"include_usage": True},
            **applied_sampling,
        }

        fallback_pairs: list[tuple[dict[str, Any], str]] = []
        drafter, _ = self._select_drafter(model, profile, is_gguf)
        has_image = any(
            isinstance(m.get("content"), list) and any(p.get("type") == "image_url" for p in m["content"])
            for m in api_messages
        )
        if drafter and has_image:
            # GenieX rejects pictures while drafting.
            drafter = None
            disclosures.append("This chat has a picture, so the drafter was not used for this reply.")
        if drafter:
            fallback_pairs.append(
                (dict(payload), "The drafter could not be used, so this reply ran without it. You can turn it off in the model's profile.")
            )
            payload |= {"spec_type": drafter["specType"], "spec_n_max": drafter["draftMax"]}
            if drafter["path"]:
                payload["spec_draft_model"] = str(drafter["path"])
        elif is_gguf and (has_image or ((profile or {}).get("llama") or {}).get("drafter") == drafters.OFF):
            payload["spec_type"] = base_payload["spec_type"] = ""  # also overrides a default given to the server
        # Fallback preserving core OpenAI samplers (temperature, top_p, presence_penalty)
        core_samplers = {k: v for k, v in applied_sampling.items() if k in _OPENAI_CORE_SAMPLERS}
        dropped_ext = [k for k in applied_sampling if k not in _OPENAI_CORE_SAMPLERS]
        if dropped_ext:
            fallback_pairs.append(
                (
                    {**base_payload, "stream_options": {"include_usage": True}, **core_samplers},
                    "GenieX rejected extended sampling parameter(s) ("
                    + ", ".join(dropped_ext)
                    + "); retried preserving temperature/top_p/presence_penalty.",
                )
            )
        minimal_safe = {**base_payload, **core_samplers}
        fallback_pairs.append(
            (
                minimal_safe,
                "GenieX rejected optional request parameters; retried with core parameters (preserving temperature/top_p/presence_penalty)."
                if dropped_ext or core_samplers
                else "",
            )
        )

        return {
            "baseUrl": self.manager.base_url,
            "payload": payload,
            "fallbackPayload": fallback_pairs[0][0],
            "fallbackPayloads": fallback_pairs,
            "disclosures": disclosures,
        }

    def default_prompt_char_budget(self, env_report: dict[str, Any] | None = None) -> int:
        return DEFAULT_PROMPT_CHAR_BUDGET

    def effective_context_tokens(
        self,
        env_report: dict[str, Any] | None = None,
        *,
        model: str | None = None,
        profile: dict[str, Any] | None = None,
    ) -> int:
        # QAIRT AI Hub bundles use a static 4096 context; llama_cpp GGUFs accept per-request nctx.
        if model and self._is_gguf_model(model):
            if isinstance(profile, dict) and isinstance(profile.get("contextSize"), int) and profile["contextSize"] > 0:
                return int(profile["contextSize"])
            if self.context_override:
                return int(self.context_override)
            return self._fitted_ctx.get(model) or self._fit_context(model, profile)
        return 4096
