"""Model catalogs, Hugging Face inspection, and runtime fit estimates."""

from __future__ import annotations

import json
import os
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from datetime import date
from functools import partial
from pathlib import Path
from typing import Callable

from app.api.geniex import find_geniex_binary, get_memory_info
from app.api.model_support import ModelActionError, _ANSI_RE, _resolve_hf_token

_HF_API_BASE = "https://huggingface.co/api"

_USER_AGENT = "GenieChatX/1.0"

_SPLIT_RE = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)

_QUANT_RE = re.compile(
    r"(?:^|[-_.])((?:UD-)?(?:IQ[1-4]_(?:XXS|XS|S|M|NL)|Q[2-8]_(?:K(?:_(?:S|M|L|XL))?|[01])|NVFP4|MXFP4|BF16|F16|F32))(?:[-_.]|$)",
    re.IGNORECASE,
)

_PARAM_B_RE = re.compile(r"(\d+(?:\.\d+)?)\s*B\b", re.IGNORECASE)

def _hf_headers() -> dict[str, str]:
    headers = {"Accept": "application/json", "User-Agent": _USER_AGENT}
    token = _resolve_hf_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers

def _hf_get_json(url: str, timeout: float = 10.0) -> object:
    req = urllib.request.Request(url, headers=_hf_headers())
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise ModelActionError(
                "Hugging Face access denied (gated/private model). Accept the model license on Hugging Face and log in via `hf auth login` or set HF_TOKEN."
            ) from exc
        if exc.code == 404:
            raise ModelActionError("Hugging Face repository not found.") from exc
        raise ModelActionError(f"Hugging Face API error: HTTP {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        raise ModelActionError(f"Failed to query Hugging Face: {exc}") from exc

def estimate_memory_fit(
    estimated_model_bytes: int | None,
    avail_phys_bytes: int,
    total_phys_bytes: int,
) -> dict[str, object]:
    """Conservatively estimate memory fit from live available RAM + runtime/KV overhead."""
    if not estimated_model_bytes or estimated_model_bytes <= 0:
        return {
            "tier": "unknown",
            "label": "Size unknown before inspection",
            "estimatedNeedBytes": None,
            "availBytes": avail_phys_bytes,
        }

    # Conservative estimate: model weights + ~25% runtime/QAIRT/llama.cpp overhead + ~900 MiB context/KV scratch.
    overhead_reserve = 900 * 1024 * 1024
    estimated_need = int(estimated_model_bytes * 1.25 + overhead_reserve)
    # Keep a safety buffer for Windows + Edge App window (~1.8 GiB minimum or 18% of total).
    headroom_budget = max(0, avail_phys_bytes - max(int(total_phys_bytes * 0.12), 1_500_000_000))

    if estimated_need <= int(headroom_budget * 0.85):
        tier = "comfortable"
        label = "Conservative estimate: should fit comfortably in current free RAM"
    elif estimated_need <= avail_phys_bytes:
        tier = "tight"
        label = "Conservative estimate: tight on current free RAM (close heavy apps)"
    else:
        tier = "exceeds"
        label = "Conservative estimate: likely exceeds current available RAM"

    return {
        "tier": tier,
        "label": label,
        "estimatedNeedBytes": estimated_need,
        "availBytes": avail_phys_bytes,
    }

def _estimate_qairt_bytes_from_name(name: str) -> int | None:
    match = _PARAM_B_RE.search(name)
    if not match:
        return None
    billions = float(match.group(1))
    # Approximate 4-bit bundled QAIRT size (~0.75-0.95 GB per 1B params including context/metadata).
    return int(billions * 900_000_000)

def parse_aihub_table(output: str) -> list[dict[str, str]]:
    """Parse ASCII/Unicode table rows emitted by `geniex model list`."""
    rows: list[dict[str, str]] = []
    for raw in (output or "").splitlines():
        line = _ANSI_RE.sub("", raw).strip()
        sep = "│" if line.startswith("│") else ("|" if line.startswith("|") else "")
        if not sep:
            continue
        parts = [part.strip() for part in line.strip(sep).split(sep)]
        if len(parts) < 2:
            continue
        name, model_type = parts[0], parts[1].lower()
        if not name or name.upper() == "NAME" or "/" not in name:
            continue
        rows.append({"name": name, "type": model_type or "llm"})
    return rows

def list_aihub_models(
    *,
    include_all: bool = False,
    binary: str | None = None,
) -> dict[str, object]:
    """List Qualcomm AI Hub models (chipset-compatible by default)."""
    exe = binary or find_geniex_binary()
    if not exe:
        raise ModelActionError("geniex.exe not found.")
    cmd = [exe, "model", "list"]
    if include_all:
        cmd.append("--all")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=20,
            creationflags=flags,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ModelActionError(f"Failed to run geniex model list: {exc}") from exc

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise ModelActionError(f"geniex model list failed: {detail or proc.returncode}")

    mem = get_memory_info()
    models: list[dict[str, object]] = []
    for row in parse_aihub_table(proc.stdout):
        est_bytes = _estimate_qairt_bytes_from_name(row["name"])
        models.append(
            {
                "name": row["name"],
                "type": row["type"],
                "compatibility": {
                    "runtime": "qairt",
                    "status": "npu_native",
                    "label": "Qualcomm AI Hub (Hexagon NPU)" if not include_all else "Qualcomm AI Hub (check chipset)",
                },
                "memoryFit": estimate_memory_fit(est_bytes, mem["availBytes"], mem["totalBytes"]),
            }
        )
    return {"includeAll": include_all, "models": models}

_HF_SORT_MAP = {
    "trending_score": "trendingScore",
    "downloads": "downloads",
    "likes": "likes",
    "last_modified": "lastModified",
}
_SEARCH_FETCH_LIMIT = 100
_SEARCH_RESULT_MAX = 60
_COMPANION_ARCHES = frozenset({"dflash", "eagle3", "clip"})
_MOE_NAME_RE = re.compile(r"-A\d+B\b|moe", re.IGNORECASE)

# Who makes each model family on the Explore tab. A model is official when its maker published it,
# or a repackager converted it to GGUF from the maker's own model.
_FAMILY_MAKERS = {
    "qwen": ("Qwen",), "deepseek": ("deepseek-ai",), "gemma": ("google",), "llama": ("meta-llama",),
    "mistral": ("mistralai",), "glm": ("zai-org",), "nemotron": ("nvidia",), "lfm": ("LiquidAI",),
    "muse": ("meta-models",), "granite": ("ibm-granite",), "minicpm": ("openbmb",),
}
_MAKERS = frozenset(org for orgs in _FAMILY_MAKERS.values() for org in orgs)
_REPACKAGERS = frozenset({"unsloth", "ggml-org", "bartowski", "lmstudio-community"})
_CHAT_PIPELINES = frozenset({"", "text-generation", "image-text-to-text", "any-to-any"})
_NOT_GENERAL_CHAT_RE = re.compile(
    r"(?:^|[-_.])(?:ocr|audio|asr|speech|voice|tts|embed\w*|rerank\w*|guard\w*|safeguard|docling|math|base|mobile)(?=[-_.]|$)",
    re.IGNORECASE,
)


def _official_maker(item: dict[str, object]) -> str | None:
    """The maker of a general chat model published by them or converted from their own model, else None."""
    owner, _, name = str(item.get("id") or "").partition("/")
    if str(item.get("pipeline_tag") or "") not in _CHAT_PIPELINES or _NOT_GENERAL_CHAT_RE.search(name):
        return None
    if owner in _MAKERS:
        return owner
    if owner not in _REPACKAGERS:
        return None
    prefix = "base_model:quantized:"
    bases = {str(t)[len(prefix):].split("/")[0] for t in item.get("tags") or [] if str(t).startswith(prefix)}
    return next(iter(bases)) if len(bases) == 1 and bases <= _MAKERS else None


def _is_chat_hf_item(item: dict[str, object]) -> bool:
    gguf = item.get("gguf") if isinstance(item.get("gguf"), dict) else {}
    arch = str(gguf.get("architecture") or "").strip().lower()
    if arch in _COMPANION_ARCHES:
        return False
    siblings = item.get("siblings")
    if isinstance(siblings, list) and siblings:
        has_weights = False
        for sib in siblings:
            if not isinstance(sib, dict):
                continue
            rfilename = str(sib.get("rfilename") or "")
            name_l = Path(rfilename).name.lower()
            if not name_l.endswith(".gguf"):
                continue
            if is_supplement_gguf(rfilename):
                continue
            has_weights = True
            break
        if not has_weights:
            return False
    return True


def search_hf_gguf(
    query: str = "",
    *,
    sort: str = "trending_score",
    limit: int = _SEARCH_RESULT_MAX,
) -> list[dict[str, object]]:
    """Search Hugging Face for chat-capable GGUF repositories."""
    clean = (query or "").strip()
    sort_key = (sort or "trending_score").strip().lower()
    api_sort = _HF_SORT_MAP.get(sort_key)
    if not api_sort:
        raise ModelActionError(f"Unsupported sort order: {sort_key}")
    params: list[tuple[str, str]] = [
        ("filter", "gguf"),
        ("sort", api_sort),
        ("direction", "-1"),
        ("limit", str(_SEARCH_FETCH_LIMIT)),
        ("expand", "downloads"),
        ("expand", "likes"),
        ("expand", "gated"),
        ("expand", "gguf"),
        ("expand", "lastModified"),
        ("expand", "siblings"),
        ("expand", "tags"),
        ("expand", "createdAt"),
        ("expand", "pipeline_tag"),
    ]
    if clean:
        params.append(("search", clean))
    data = _hf_get_json(f"{_HF_API_BASE}/models?{urllib.parse.urlencode(params)}")
    if not isinstance(data, list):
        return []

    out: list[dict[str, object]] = []
    for item in data:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        if not _is_chat_hf_item(item):
            continue
        repo_id = str(item["id"])
        gguf = item.get("gguf") if isinstance(item.get("gguf"), dict) else {}
        arch = str(gguf.get("architecture") or "").strip()
        total_params = gguf.get("total")
        ctx_len = gguf.get("context_length")
        out.append(
            {
                "id": repo_id,
                "downloads": int(item.get("downloads") or 0),
                "likes": int(item.get("likes") or 0),
                "gated": bool(item.get("gated", False)),
                "private": bool(item.get("private", False)),
                "updatedAt": str(item.get("lastModified") or "") or None,
                "architecture": arch or None,
                "parameters": int(total_params) if isinstance(total_params, (int, float)) and total_params > 0 else None,
                "contextLength": int(ctx_len) if isinstance(ctx_len, int) and ctx_len > 0 else None,
                "isMoe": bool(_MOE_NAME_RE.search(repo_id)),
                "hasDrafter": any(
                    str(s.get("rfilename") or "").lower().endswith(".gguf") and is_draft_gguf(str(s["rfilename"]))
                    for s in item.get("siblings") or [] if isinstance(s, dict)
                ),
                "createdAt": str(item.get("createdAt") or "") or None,
                "officialMaker": _official_maker(item),
                "baseModel": next((str(t)[21:] for t in item.get("tags") or [] if str(t).startswith("base_model:quantized:")), None),
            }
        )
        if len(out) >= limit:
            break
    return out

def _detect_quant_tag(filename: str) -> str:
    rel = filename.replace("\\", "/")
    base = Path(rel).name
    stem = _SPLIT_RE.sub("", base)
    match = _QUANT_RE.search(stem)
    if match:
        return match.group(1).upper()
    # Many split GGUFs place shards inside a quant folder, e.g. Q4_0/model-00001-of-00002.gguf.
    for part in reversed(Path(rel).parts[:-1]):
        part_match = _QUANT_RE.search(part)
        if part_match:
            return part_match.group(1).upper()
    return Path(stem).stem.upper()

# "MTP" counts only at the start of a name: elsewhere it marks a full model with its drafter built in.
_DRAFT_NAME_RE = re.compile(
    r"^mtp[-_.]|(?:^|[-_.])(?:dflash\d*|dspark\d*|eagle-?3|lilicorr|draft|drafter|fastmtp)(?=[-_.]|$)", re.IGNORECASE
)


def is_draft_gguf(path: str | Path) -> bool:
    """Drafters (speculative decoding) speed up another model and are not chat models."""
    p = Path(str(path).replace("\\", "/"))
    return bool(_DRAFT_NAME_RE.search(p.stem)) or p.parent.name.lower() == "mtp"


_SUPPLEMENT_DIRS = frozenset({
    "lora", "loras", "qlora", "adapter", "adapters",
    "control-vectors", "control_vectors", "cvec", "imatrix", "vocab",
})
_SUPPLEMENT_ALWAYS_RE = re.compile(
    r"(?:^|[-_.])(?:control[-_.]?vector|cvec|vocab|ggml-vocab)(?=[-_.]|$)", re.IGNORECASE
)
_ADAPTER_NAME_RE = re.compile(
    r"(?:^|[-_.])(?:lora|qlora|adapter)(?=[-_.]|$)", re.IGNORECASE
)
_NON_FLOAT_QUANT_RE = re.compile(
    r"(?:^|[-_.])(?:UD-)?(?:IQ[1-4]_(?:XXS|XS|S|M|NL)|Q[2-8]_(?:K(?:_(?:S|M|L|XL))?|[01])|NVFP4|MXFP4)(?:[-_.]|$)",
    re.IGNORECASE,
)


def is_supplement_gguf(path: str | Path) -> bool:
    """True for non-model repo supplements (projectors, drafters, LoRAs, adapters, imatrix, control vectors, vocab)."""
    p = Path(str(path).replace("\\", "/"))
    name_l = p.name.lower()
    if "mmproj" in name_l or is_draft_gguf(p):
        return True
    if any(part.lower() in _SUPPLEMENT_DIRS for part in p.parts[:-1]):
        return True
    stem = Path(_SPLIT_RE.sub("", p.name)).stem
    if _SUPPLEMENT_ALWAYS_RE.search(stem):
        return True
    if "imatrix" in name_l and not _QUANT_RE.search(stem):
        return True
    # LoRA/adapter GGUFs are unquantized or F16/BF16; quantized merged models mentioning LoRA are kept.
    if _ADAPTER_NAME_RE.search(stem) and not _NON_FLOAT_QUANT_RE.search(stem):
        return True
    return False

def _classify_gguf_compatibility(quant: str) -> dict[str, object]:
    q = quant.upper()
    if q == "Q4_0":
        return {
            "status": "npu_recommended",
            "label": "Recommended starting point for Hexagon NPU (Q4_0)",
            "rank": 0,
        }
    if q == "Q8_0":
        # GenieX: "Use Q4_0 / Q8_0 for a clean NPU run".
        return {
            "status": "npu_native",
            "label": "Runs on Hexagon NPU (Q8_0): larger than Q4_0, closer to full quality",
            "rank": 1,
        }
    if re.fullmatch(r"(UD-)?Q[4-8]_(K(_S|_M|_L|_XL)?|[01])", q):
        return {
            "status": "gpu_cpu_supported",
            "label": "Compatible via llama.cpp (Adreno GPU / CPU)",
            "rank": 2,
        }
    if re.fullmatch(r"(UD-)?Q[23]_K(_S|_M|_L|_XL)?", q):
        return {
            "status": "gpu_cpu_supported",
            "label": "Low-bit GGUF (GPU / CPU): smaller, with some quality loss",
            "rank": 3,
        }
    if q.startswith("IQ") or q.startswith("UD-IQ"):
        return {
            "status": "gpu_cpu_supported",
            "label": "Importance-quantized GGUF (GPU / CPU)",
            "rank": 3,
        }
    if q in {"F16", "BF16", "F32"}:
        return {
            "status": "heavy_or_unoptimized",
            "label": "Uncompressed / heavy precision (typically large for laptop NPU)",
            "rank": 4,
        }
    return {
        "status": "heavy_or_unoptimized",
        "label": "Unrecognized file type: check the model page before downloading",
        "rank": 4,
    }

def _classify_llama_gguf_compatibility(quant: str, runtime_id: str) -> dict[str, object]:
    q = quant.upper()
    target_label = "NVIDIA CUDA" if runtime_id == "llama-cuda" else "x64 CPU"
    if q == "Q4_K_M":
        return {
            "status": "npu_recommended",
            "label": f"Recommended starting point for {target_label} (Q4_K_M)",
            "rank": 0,
        }
    if q in {"Q5_K_M", "Q4_K_S", "Q4_0", "Q4_1", "Q5_K_S", "Q6_K", "Q8_0"}:
        rank = 1 if q in {"Q5_K_M", "Q4_K_S", "Q4_0"} else 2
        return {
            "status": "gpu_cpu_supported",
            "label": f"Well-supported GGUF quant for {target_label}",
            "rank": rank,
        }
    if re.fullmatch(r"Q[4-8]_K_[SML]|Q[4-8]_K|Q[4-8]_[01]", q):
        # Bartowski's _L files keep the embedding and output weights at Q8_0; otherwise the same as the base quant.
        return {
            "status": "gpu_cpu_supported",
            "label": f"Well-supported GGUF quant for {target_label}",
            "rank": 2,
        }
    if re.fullmatch(r"UD-Q[4-8]_K_XL", q):
        return {
            "status": "gpu_cpu_supported",
            "label": f"Unsloth Dynamic quant, well-supported on {target_label}",
            "rank": 2,
        }
    if re.fullmatch(r"(UD-)?Q[23]_K(_S|_M|_L|_XL)?", q):
        return {
            "status": "gpu_cpu_supported",
            "label": f"Low-bit quant for {target_label}: smaller, with some quality loss",
            "rank": 3,
        }
    if q.startswith("IQ") or q.startswith("UD-IQ"):
        return {
            "status": "gpu_cpu_supported",
            "label": f"Importance-quantized GGUF ({target_label})",
            "rank": 2,
        }
    if q in {"NVFP4", "MXFP4"}:
        return {
            "status": "gpu_cpu_supported",
            "label": f"4-bit FP4 quant ({q}): fastest on RTX 50-series GPUs; older cards run it without that speed-up",
            "rank": 2,
        }
    if q in {"F16", "BF16", "F32"}:
        return {
            "status": "heavy_or_unoptimized",
            "label": f"Unquantized / very large precision for {target_label}",
            "rank": 4,
        }
    return {
        "status": "heavy_or_unoptimized",
        "label": "Unrecognized file type: check the model page before downloading",
        "rank": 4,
    }

def _infer_param_billions(name: str, model_bytes: int | None, quant: str) -> float:
    match = _PARAM_B_RE.search(name or "")
    if match:
        try:
            val = float(match.group(1))
            if 0.2 <= val <= 500.0:
                return val
        except ValueError:
            pass
    if model_bytes and model_bytes > 0:
        q = (quant or "").upper()
        bytes_per_param = 0.58 if ("4" in q) else (0.72 if "5" in q else (0.85 if "6" in q else (1.05 if "8" in q else 2.0)))
        return max(0.5, model_bytes / (bytes_per_param * 1_000_000_000))
    return 7.0

def _estimate_kv_cache_bytes(
    param_b: float,
    context_length: int,
    *,
    architecture: str = "",
    layer_count: int | None = None,
    head_count_kv: int | None = None,
    global_head_count_kv: int | None = None,
    head_dim_k: int | None = None,
    head_dim_v: int | None = None,
    kv_type_k: str | None = None,
    kv_type_v: str | None = None,
    model_name: str = "",
    attention_layers: int | None = None,
    slots: int = 4,
) -> int:
    """Estimate runtime KV-cache (+ hybrid recurrent state) footprint in bytes; slots: replies at once, 4 for llama serve unless set, 1 for GenieX."""
    ctx = max(1024, int(context_length or 4096))
    k_bpe = KV_BYTES.get(str(kv_type_k or "").lower(), 2.0)
    v_bpe = KV_BYTES.get(str(kv_type_v or "").lower(), 2.0)
    arch = (architecture or "").strip().lower()
    name_l = (model_name or "").strip().lower()
    layers = layer_count if isinstance(layer_count, int) and layer_count > 0 else None

    if arch in {"qwen35", "qwen3next"} or "qwen3.5" in name_l:
        # Hybrid Gated DeltaNet: 1 in 4 layers uses full-attention KV cache; 3 in 4 hold compact fixed state.
        eff_layers = layers or (24 if param_b <= 3.0 else (32 if param_b <= 12.0 else (64 if param_b <= 36.0 else 48)))
        full_layers = max(1, eff_layers // 4)
        d_k = head_dim_k if isinstance(head_dim_k, int) and head_dim_k > 0 else 256
        d_v = head_dim_v if isinstance(head_dim_v, int) and head_dim_v > 0 else d_k
        kv_heads = head_count_kv if isinstance(head_count_kv, int) and head_count_kv > 0 else (
            2 if param_b <= 2.5 else (4 if param_b <= 14.0 else 8)
        )
        kv = full_layers * kv_heads * (d_k * k_bpe + d_v * v_bpe) * ctx
        # Recurrent state per linear layer (Qwen3.5 config: 32 value heads x 128 x 128, f32), one per slot.
        deltanet_state = max(0, eff_layers - full_layers) * 2_200_000 * slots
        return int(kv + deltanet_state)

    if arch.startswith(("lfm2", "lfm3")) or "lfm2" in name_l or "lfm3" in name_l:
        eff_layers = layers or (16 if param_b <= 2.0 else 24)
        full_layers = max(2, int(round(eff_layers * 0.27)))  # LFM3: 6 of 24, LFM2.5: 8 of 30 layers keep a full KV cache
        d_k = head_dim_k if isinstance(head_dim_k, int) and head_dim_k > 0 else 64
        d_v = head_dim_v if isinstance(head_dim_v, int) and head_dim_v > 0 else d_k
        kv_heads = head_count_kv if isinstance(head_count_kv, int) and head_count_kv > 0 else 8
        kv = full_layers * kv_heads * (d_k * k_bpe + d_v * v_bpe) * ctx
        return int(kv + (16 * 1024 * 1024))

    if arch in {"gemma3", "gemma4"} or "gemma-3" in name_l or "gemma-4" in name_l or "gemma3" in name_l or "gemma4" in name_l:
        eff_layers = layers or (26 if param_b <= 3.0 else (34 if param_b <= 5.0 else (48 if param_b <= 15.0 else 62)))
        global_layers = max(1, eff_layers // 6)
        local_layers = max(0, eff_layers - global_layers)
        is_gemma4 = arch == "gemma4" or "gemma-4" in name_l or "gemma4" in name_l
        d_k = head_dim_k if isinstance(head_dim_k, int) and head_dim_k > 0 else 256
        d_v = head_dim_v if isinstance(head_dim_v, int) and head_dim_v > 0 else d_k
        local_dk = min(d_k, 256) if is_gemma4 else d_k
        local_dv = min(d_v, 256) if is_gemma4 else d_v
        kv_heads = head_count_kv if isinstance(head_count_kv, int) and head_count_kv > 0 else (4 if param_b <= 5.0 else 8)
        # llama.cpp sizes the sliding-window cache at one window (Gemma: 1024) per slot + 512 cells.
        local = kv_heads * (local_dk * k_bpe + local_dv * v_bpe) * local_layers * min(ctx, 1024 * slots + 512)
        if is_gemma4:
            # Gemma 4 global layers have their own count of 512-dim KV heads (12B: 1, 26B-A4B: 2).
            return int(local + global_layers * (global_head_count_kv or head_count_kv or 1) * 512 * (k_bpe + v_bpe) * ctx)
        return int(local + kv_heads * (d_k * k_bpe + d_v * v_bpe) * global_layers * ctx)

    # Gated Llama configs can be unavailable in Explore. Use their published
    # attention layouts instead of the generic parameter-count approximation.
    if not layers and arch == "llama":
        for family, blocks, dim in (("llama-3.2-1b", 16, 64), ("llama-3.2-3b", 28, 128), ("llama-3.1-8b", 32, 128)):
            if family in name_l:
                return int(blocks * 8 * dim * (k_bpe + v_bpe) * ctx)

    if layers and isinstance(head_count_kv, int) and head_count_kv > 0:
        d_k = head_dim_k if isinstance(head_dim_k, int) and head_dim_k > 0 else 128
        d_v = head_dim_v if isinstance(head_dim_v, int) and head_dim_v > 0 else d_k
        # Hybrid models (e.g. Nemotron-H, Granite hybrid) keep a KV cache only in their attention layers.
        kv_layers = attention_layers if isinstance(attention_layers, int) and 0 < attention_layers <= layers else layers
        return int(kv_layers * head_count_kv * (d_k * k_bpe + d_v * v_bpe) * ctx)

    kv_scale = (k_bpe + v_bpe) / 4.0
    mb_per_1k = max(20.0, min(420.0, param_b * 12.0)) * kv_scale
    return int(mb_per_1k * (ctx / 1024.0) * 1024 * 1024)

def model_shape_from_config(cfg: dict[str, object], *, slots: int = 4, ubatch: int = 512) -> dict[str, int] | None:
    """KV bytes per token and fixed cache bytes (f16) from a Hugging Face config.json, by llama.cpp's sizing rules."""
    c = {**cfg, **(cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {})}
    try:
        layers, hidden, vocab = int(c["num_hidden_layers"]), int(c["hidden_size"]), int(c["vocab_size"])
        kv_heads = int(c.get("num_key_value_heads") or c["num_attention_heads"])
        head_dim = int(c.get("head_dim") or hidden // int(c["num_attention_heads"]))
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return None
    layer_types = c.get("layer_types") if isinstance(c.get("layer_types"), list) else []
    pattern = c.get("hybrid_override_pattern") if isinstance(c.get("hybrid_override_pattern"), str) else ""
    per_kv_layer = kv_heads * head_dim * 2 * 2  # K and V, f16
    fixed = 0
    try:
        if pattern:  # Nemotron-H: "*" attention, "M" Mamba-2
            per_token = pattern.count("*") * per_kv_layer
            heads, hdim, state = int(c["mamba_num_heads"]), int(c["mamba_head_dim"]), int(c["ssm_state_size"])
            conv = (int(c.get("conv_kernel") or 4) - 1) * (heads * hdim + 2 * int(c.get("n_groups") or 1) * state)
            fixed = pattern.count("M") * slots * 4 * (heads * hdim * state + conv)
        elif layer_types:
            full = layer_types.count("full_attention")
            if c.get("global_head_dim"):  # Gemma 4: own KV head count and size on full-attention layers
                per_token = full * int(c.get("num_global_key_value_heads") or kv_heads) * int(c["global_head_dim"]) * 2 * 2
            else:
                per_token = full * per_kv_layer
            swa = layer_types.count("sliding_attention")
            if swa and c.get("sliding_window"):
                cells = -(-(int(c["sliding_window"]) * slots + ubatch) // 256) * 256
                fixed += swa * per_kv_layer * cells
            lin = layer_types.count("linear_attention")
            if lin:
                vh, kh = int(c["linear_num_value_heads"]), int(c["linear_num_key_heads"])
                kd, vd = int(c["linear_key_head_dim"]), int(c["linear_value_head_dim"])
                k = int(c.get("linear_conv_kernel_dim") or 4)
                fixed += lin * slots * 4 * (vh * kd * vd + (k - 1) * (2 * kh * kd + vh * vd))
            fixed += layer_types.count("conv") * slots * 4 * hidden * int(c.get("conv_L_cache") or 3)
        else:
            per_token = layers * per_kv_layer
    except (KeyError, TypeError, ValueError):
        return None
    return {
        "kvPerToken": per_token,
        "fixedKvBytes": fixed,
        "vocabSize": vocab,
        "embeddingParams": 0 if c.get("tie_word_embeddings") else vocab * hidden,
        "isMoe": int(any(int(c.get(k) or 0) > 1 for k in ("num_local_experts", "num_experts", "n_routed_experts"))),
    }

def fetch_model_shape(repo_id: str, card_data: object, *, slots: int = 4) -> dict[str, int] | None:
    """Shape of a GGUF repo's base model from its published config.json; None when it cannot be read."""
    bases = (card_data or {}).get("base_model") if isinstance(card_data, dict) else None
    candidates = [bases] if isinstance(bases, str) else [b for b in (bases or []) if isinstance(b, str)]
    candidates.append(re.sub(r"[-_]gguf$", "", repo_id, flags=re.IGNORECASE))
    for base in dict.fromkeys(candidates):
        try:
            cfg = _hf_get_json(f"https://huggingface.co/{urllib.parse.quote(base, safe='/')}/resolve/main/config.json")
        except ModelActionError:
            continue
        shape = model_shape_from_config(cfg, slots=slots) if isinstance(cfg, dict) else None
        if shape:
            return shape
    return None

TIGHT_FIT_LIMIT = 32_768  # a tight or partly offloaded fit is worth it up to here, not beyond


# Bytes llama.cpp uses per value of conversation memory (its KV cache) in each format.
KV_BYTES = {"f16": 2.0, "q8_0": 1.0625, "q5_0": 0.6875, "q4_0": 0.5625}


def context_steps(largest: int, smallest: int = 16_384) -> list[int]:
    """Sizes to try, from the largest down to the smallest, in steps of x1.5 and x2."""
    largest = max(largest, smallest)
    steps, size = {largest, smallest}, smallest
    while size < largest:
        steps.update(s for s in (size, size * 3 // 2) if s < largest)
        size *= 2
    return sorted(steps, reverse=True)


def choose_fitting_context(
    options: list[int], fit_at: Callable[[int], dict], *, tight_limit: int | None = TIGHT_FIT_LIMIT
) -> tuple[int, str]:
    """Largest size that fits comfortably; a tight full-GPU fit only up to tight_limit (None: any); else the smallest.

    Partial GPU offload is never chosen: a smaller context that stays on the GPU is better (llama.cpp's own
    fit shrinks the context before it moves layers off the GPU).
    """
    for context in options:
        fit = fit_at(context)
        tier = str(fit.get("tier"))
        if tier == "comfortable":
            return context, tier
        if tier == "tight" and fit.get("offloadMode") not in ("partial_offload", "partial_gpu") and (tight_limit is None or context <= tight_limit):
            return context, tier
    return options[-1], "exceeds"


CHAT_SMALLEST_CONTEXT = 4096
# The most context a split mixture-of-experts model starts with: Qwen's model cards advise at least 128K for thinking.
MOE_SPLIT_CONTEXT = 131_072
# Measured with `llama fit-params --cpu-moe`: what stays on the GPU is 4% of Qwen3 30B-A3B and 15% of Gemma 4 26B-A4B.
_MOE_GPU_SHARE = 0.15


def drafter_crowds(model_max: int, fit_at: Callable[[int], dict]) -> bool:
    """True when a model with its drafter has no room on the GPU for a useful chat: llama serve would cut it to 4K."""
    fit = fit_at(min(_USABLE_CONTEXT, model_max))
    return fit.get("offloadMode") == "partial_offload" and fit.get("recommendedGpuLayers") != 99


def split_context(model_max: int, is_moe: bool, fit_at: Callable[[int], dict]) -> int:
    """Context the app loads a model with when it is too big for the GPU, so that part of it runs from system RAM.

    A mixture-of-experts model keeps its conversation on the GPU, so it gets as much as fits there (as llama sizes it).
    """
    if is_moe:
        def experts_only(context: int) -> dict:
            fit = fit_at(context)
            only = fit.get("offloadMode") == "partial_offload" and fit.get("recommendedGpuLayers") == 99
            return {"tier": "comfortable" if only else "exceeds"}
        context = largest_fitting_context(min(MOE_SPLIT_CONTEXT, model_max), experts_only, min(CHAT_SMALLEST_CONTEXT, model_max))
        if context:
            return context
    return min(_USABLE_CONTEXT, model_max)


def chat_context_for_memory(model_max: int, fit_at: Callable[[int], dict]) -> int:
    """The most context, up to the model's own, that fits free memory (where llama serve's GPU fit does not apply)."""
    if model_max <= CHAT_SMALLEST_CONTEXT:
        return model_max
    return choose_fitting_context(context_steps(model_max, CHAT_SMALLEST_CONTEXT), fit_at)[0]


def gpu_chat_context(model_max: int, fit_at: Callable[[int], dict], is_moe: bool) -> int:
    """The most context that keeps the model on the GPU; a useful one when it has to be split with system RAM anyway."""
    context = chat_context_for_memory(model_max, fit_at)
    split = split_context(model_max, is_moe, fit_at)
    # On Adreno "cpu_only" means free RAM is too short as well, so a longer context would only make that worse.
    if fit_at(context).get("offloadMode") in ("full_gpu", "unknown", "cpu_only") or fit_at(split).get("offloadMode") == "cpu_only":
        return context
    return split


def largest_fitting_context(largest: int, fit_at: Callable[[int], dict], smallest: int = 4096) -> int | None:
    """Largest context (in 256-token steps) that fits comfortably on the GPU; None if not even the smallest does."""
    def ok(context: int) -> bool:
        return str(fit_at(context).get("tier")) == "comfortable"
    if ok(largest):
        return largest
    if not ok(smallest):
        return None
    lo, hi = smallest // 256, largest // 256
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if ok(mid * 256) else (lo, mid - 1)
    return lo * 256

# The Adreno X1-85 allocates at most 1996 MB at once, and GenieX puts the KV cache in one piece: Granite 4.2 3B loads
# with 1920 MiB of it (24K context) and fails with 2240 MiB, however much memory is free.
_ADRENO_LARGEST_KV_BYTES = 1920 * 1024**2


def adreno_gpu_bytes(total_phys_bytes: int) -> int:
    """GPU memory llama.cpp counts as free on Adreno OpenCL: half of system RAM, less the 1 GiB it sets aside.

    A 15.6 GiB Snapdragon X lists 7987 MiB, 6963 free: Granite 4.2 3B failed to load with 7150 MiB (64K context) while
    9.8 GiB of RAM was free. Worked out here because some builds list nothing when their output is captured.
    """
    return max(0, total_phys_bytes // 2 - 1024**3)


def gpu_reserve_bytes(total_vram_bytes: int | None) -> int:
    """GPU memory llama serve is told to keep free: its own 1 GiB default, or an eighth of a card under 8 GB."""
    return min(1024**3, total_vram_bytes // 8) if total_vram_bytes else 1024**3


def usable_gpu_bytes(gpu: dict[str, object] | None) -> int | None:
    """What the GPU had free before a model loaded; at least all but 1 GiB, whatever other apps hold right now."""
    total = (gpu or {}).get("totalVramBytes")
    return max(int((gpu or {}).get("freeVramBytes") or 0), int(total) - 1024**3) if total else None


def cuda_fit_budget(total: int | None, available: int) -> int:
    """Approximate llama's fit on Windows, where CUDA and nvidia-smi report different free memory."""
    if not total:
        return max(0, available - gpu_reserve_bytes(total))
    mib = 1024**2
    # After allowing for --fit-target, the 4 and 12 GiB runs left about 768 and
    # 896 MiB for other allocations. Interpolate between them, then level off.
    overhead = 768 * mib + min(128 * mib, max(0, total - 4096 * mib) // 64)
    # Don't subtract the desktop's allocations twice. Keep room even on a busy GPU.
    return max(0, min(total - overhead - gpu_reserve_bytes(total), available - 256 * mib))


def cuda_auto_context(largest: int, fit_at: Callable[[int], dict], is_moe: bool) -> int:
    context = largest_fitting_context(largest, fit_at)
    if context:
        return context
    # A tight 4K fit still goes through llama's auto-fit, not the 16K split fallback.
    floor = min(largest, CHAT_SMALLEST_CONTEXT)
    if not is_moe and fit_at(floor).get("offloadMode") == "full_gpu":
        return floor
    return split_context(largest, is_moe, fit_at)


def estimate_llama_fit(
    estimated_model_bytes: int | None,
    *,
    runtime_id: str,
    avail_phys_bytes: int,
    total_phys_bytes: int,
    total_vram_bytes: int | None = None,
    free_vram_bytes: int | None = None,
    context_length: int = 4096,
    model_name: str = "",
    quant: str = "",
    layer_count: int | None = None,
    architecture: str = "",
    param_billions: float | None = None,
    head_count_kv: int | None = None,
    global_head_count_kv: int | None = None,
    head_dim_k: int | None = None,
    head_dim_v: int | None = None,
    kv_type_k: str | None = None,
    kv_type_v: str | None = None,
    attention_layers: int | None = None,
    model_shape: dict[str, int] | None = None,
    param_count: int | None = None,
    measured_need_bytes: int | None = None,
    extra_vram_bytes: int = 0,
    is_moe: bool = False,
    slots: int = 4,
    geniex_compute: str | None = None,
    kv_in_ram: bool = False,
) -> dict[str, object]:
    """Estimate VRAM + KV-cache + CPU/RAM offload fit for llama.cpp CUDA or CPU.

    model_shape (from model_shape_from_config) gives the exact KV cache, logits buffer and the input embedding
    llama.cpp keeps in system RAM; without it the KV cache is estimated from GGUF metadata or the model family.
    """
    if not estimated_model_bytes or estimated_model_bytes <= 0:
        return {
            "tier": "unknown",
            "offloadMode": "unknown",
            "label": "Size unknown before inspection",
            "estimatedNeedBytes": None,
            "estimatedKvBytes": None,
            "recommendedContext": context_length,
            "recommendedGpuLayers": 0 if runtime_id == "llama-cpu" else 99,
            "availBytes": avail_phys_bytes,
            "availVramBytes": free_vram_bytes or total_vram_bytes,
        }

    param_b = (
        float(param_billions)
        if isinstance(param_billions, (int, float)) and 0.2 <= float(param_billions) <= 500.0
        else _infer_param_billions(model_name, estimated_model_bytes, quant)
    )
    shape = model_shape or {}
    if shape.get("kvPerToken"):
        k_bpe = KV_BYTES.get(str(kv_type_k or "").lower(), 2.0)
        v_bpe = KV_BYTES.get(str(kv_type_v or "").lower(), 2.0)
        kv_bytes = int(shape["fixedKvBytes"] + shape["kvPerToken"] * ((k_bpe + v_bpe) / 4.0) * max(1024, int(context_length or 4096)))
    else:
        kv_bytes = _estimate_kv_cache_bytes(
            param_b,
            context_length,
            architecture=architecture,
            layer_count=layer_count,
            head_count_kv=head_count_kv,
            global_head_count_kv=global_head_count_kv,
            head_dim_k=head_dim_k,
            head_dim_v=head_dim_v,
            kv_type_k=kv_type_k,
            kv_type_v=kv_type_v,
            model_name=model_name,
            attention_layers=attention_layers,
            slots=slots,
        )
    weight_bytes = int(estimated_model_bytes)
    if runtime_id == "llama-cuda":
        # llama.cpp keeps an untied input embedding in system RAM; its share of the file is the share of parameters.
        embd_params = int(shape.get("embeddingParams") or 0)
        # GGUF-only listings lack config.json. Use the published untied embedding
        # dimensions for these layouts; the 32-layer Qwen3.5 4B has tied weights.
        if not shape and architecture == "qwen35" and layer_count == 32 and 8 <= param_b <= 10:
            embd_params = 248_320 * 4096
            param_count = int(param_b * 1e9)
        elif not shape and architecture == "llama" and layer_count == 42 and head_count_kv == 2 and "minicpm5" in model_name.lower():
            embd_params = 130_560 * 2048
            param_count = 2_600_000_000
        if embd_params and param_count and param_count > embd_params:
            weight_bytes -= int(estimated_model_bytes * embd_params / param_count)
        # Working space: a loaded Granite 4.2 8B used 90 MiB at 16K, growing about 1 KiB per token of context.
        runtime_overhead = 128 * 1024 * 1024 + max(1024, int(context_length or 4096)) * 1024
        # Small Qwen3.5 runs need additional fixed workspace beyond the KV estimate.
        if (architecture == "qwen35" or "qwen3.5" in model_name.lower()) and param_b <= 2.5:
            runtime_overhead += 128 * 1024**2
    else:
        runtime_overhead = 384 * 1024 * 1024
        # GenieX by its "Run on" setting, measured on a Snapdragon X with Granite 4.2 3B, Ministral 3 3B and Qwen3.5 2B.
        if geniex_compute == "gpu":
            runtime_overhead = 512 * 1024 * 1024 + kv_bytes  # its working space holds the KV cache once more
        elif geniex_compute == "cpu":
            runtime_overhead = 1843 * 1024 * 1024
        elif geniex_compute:
            runtime_overhead = 320 * 1024 * 1024 + max(1024, int(context_length or 4096)) * 2048
    # Omni's audio/vision/speech projector needs working buffers beyond its weights.
    # Observed extra allocation: about 512 MiB on CUDA and 768 MiB on shared OpenCL.
    # Keep ordinary LFM3 text models unchanged; measured fit-params excludes this projector.
    omni_overhead = 0
    if "lfm3-omni" in model_name.lower():
        omni_overhead = {"llama-cuda": 512, "llama-opencl": 768}.get(runtime_id, 0) * 1024**2
    runtime_overhead += omni_overhead
    extra_vram = max(0, int(extra_vram_bytes or 0))
    moe_active = bool(is_moe or shape.get("isMoe"))
    # llama's own figure for a downloaded model replaces the estimate.
    estimated_need = ((measured_need_bytes + omni_overhead) if measured_need_bytes else weight_bytes + kv_bytes + runtime_overhead) + extra_vram
    ram_headroom = max(0, avail_phys_bytes - max(int(total_phys_bytes * 0.12), 1_500_000_000))
    # Everything in system RAM (CPU, GenieX). Each share is counted once: together they make estimated_need.
    ram_breakdown = {
        "vramBytes": 0,
        "modelVramBytes": 0,
        "drafterVramBytes": extra_vram,
        "kvVramBytes": kv_bytes,
        "ramBytes": max(0, estimated_need - kv_bytes - extra_vram),
        "unifiedMemory": True,
        "vramBudgetBytes": avail_phys_bytes,
        "isMoe": moe_active,
        "drafterBytes": extra_vram,
    }

    if runtime_id == "llama-opencl":
        gib = 1024 * 1024 * 1024
        ctx_text = f"{context_length // 1024}K" if context_length % 1024 == 0 else f"~{round(context_length / 1024)}K"
        need_text = f"~{estimated_need / gib:.1f} GiB"
        # Adreno OpenCL on ARM64 shares system memory; never double-count VRAM + RAM.
        gpu_limit = adreno_gpu_bytes(total_phys_bytes)
        gpu_budget = min(avail_phys_bytes, gpu_limit)
        gpu_ratio = 0.0
        if estimated_need <= min(ram_headroom, gpu_limit):
            tier = "comfortable"
            offload_mode = "full_gpu"
            rec_ngl = 99
            label = f"Fits in shared memory on Adreno OpenCL with {ctx_text} context ({need_text})"
        elif estimated_need <= gpu_budget:
            tier = "tight"
            offload_mode = "full_gpu"
            rec_ngl = 99
            label = f"Tight in shared memory on Adreno OpenCL with {ctx_text} context ({need_text}): close heavy apps"
        elif int(weight_bytes * 0.5) + kv_bytes <= avail_phys_bytes:
            tier = "tight"
            offload_mode = "partial_gpu"
            # Each layer on the GPU brings its share of the conversation with it.
            ratio = max(0.0, min(0.95, (gpu_budget - runtime_overhead - extra_vram) / max(1, weight_bytes + kv_bytes)))
            total_layers = int(layer_count) if isinstance(layer_count, int) and layer_count > 0 else 32
            rec_ngl = max(1, int(total_layers * ratio))
            gpu_ratio = rec_ngl / total_layers
            label = f"Partial Adreno OpenCL offload (~{rec_ngl}/{total_layers} layers) in shared memory ({need_text})"
        else:
            tier = "exceeds"
            offload_mode = "cpu_only"
            rec_ngl = 0
            label = f"Exceeds shared memory ({need_text} needed at {ctx_text} context)"
        if offload_mode == "full_gpu":
            gpu_model_bytes = max(0, estimated_need - extra_vram - kv_bytes)
            gpu_drafter_bytes = extra_vram
            gpu_kv_bytes = kv_bytes
            spill_ram_bytes = 0
        elif offload_mode == "partial_gpu":
            gpu_model_bytes = int(weight_bytes * gpu_ratio) + runtime_overhead
            gpu_drafter_bytes = extra_vram
            gpu_kv_bytes = int(kv_bytes * gpu_ratio)
            spill_ram_bytes = max(0, estimated_need - gpu_model_bytes - gpu_drafter_bytes - gpu_kv_bytes)
        else:
            gpu_model_bytes = 0
            gpu_drafter_bytes = 0
            gpu_kv_bytes = 0
            spill_ram_bytes = estimated_need
        return {
            "tier": tier,
            "offloadMode": offload_mode,
            "label": label,
            "estimatedNeedBytes": estimated_need,
            "estimatedKvBytes": kv_bytes,
            "recommendedContext": context_length,
            "recommendedGpuLayers": rec_ngl,
            "availBytes": avail_phys_bytes,
            "availVramBytes": None,
            "memoryBreakdown": {
                "vramBytes": gpu_model_bytes + gpu_drafter_bytes + gpu_kv_bytes,
                "modelVramBytes": gpu_model_bytes,
                "drafterVramBytes": gpu_drafter_bytes,
                "kvVramBytes": gpu_kv_bytes,
                "ramBytes": spill_ram_bytes,
                "sharedBytes": estimated_need,
                "unifiedMemory": True,
                "vramBudgetBytes": gpu_budget,
                "isMoe": moe_active,
                "drafterBytes": extra_vram,
            },
        }

    if runtime_id == "llama-cpu":
        if geniex_compute == "gpu" and kv_bytes > _ADRENO_LARGEST_KV_BYTES:
            tier = "exceeds"
            label = f"{context_length} context is too long for this model on the graphics chip: choose a shorter one, or run on the NPU"
        elif estimated_need <= ram_headroom:
            tier = "comfortable"
            label = f"CPU fit: fits in available RAM at {context_length} ctx (expect CPU token speeds)"
        elif estimated_need <= avail_phys_bytes:
            tier = "tight"
            label = f"CPU tight: close to free RAM at {context_length} ctx (close heavy apps)"
        else:
            tier = "exceeds"
            label = f"Exceeds current free RAM (~{estimated_need / (1024**3):.1f} GiB needed incl. KV cache)"
        return {
            "tier": tier,
            "offloadMode": "cpu_only",
            "label": label,
            "estimatedNeedBytes": estimated_need,
            "estimatedKvBytes": kv_bytes,
            "recommendedContext": context_length,
            "recommendedGpuLayers": 0,
            "availBytes": avail_phys_bytes,
            "availVramBytes": None,
            "memoryBreakdown": ram_breakdown,
        }

    # NVIDIA CUDA VRAM + partial CPU/RAM offload calculation
    # Free GPU memory now; with only the total, about 1 GiB is in use by Windows and apps.
    gib = 1024 * 1024 * 1024
    ctx_text = f"{context_length // 1024}K" if context_length % 1024 == 0 else f"~{round(context_length / 1024)}K"
    need_text = f"~{estimated_need / gib:.1f} GiB"
    usable_vram = free_vram_bytes if (free_vram_bytes is not None and free_vram_bytes > 0) else max(0, (total_vram_bytes or 0) - gib)
    vram_budget = cuda_fit_budget(total_vram_bytes, usable_vram)
    # With --no-kv-offload the conversation is kept in system RAM and only the rest needs the GPU.
    ram_kv = kv_bytes if kv_in_ram else 0
    gpu_kv = kv_bytes - ram_kv
    gpu_need = estimated_need - ram_kv
    gpu_text = f"~{gpu_need / gib:.1f} GiB"

    if usable_vram <= 0:
        return {
            "tier": "unknown",
            "offloadMode": "unknown",
            "label": "GPU VRAM unknown — verify VRAM before loading full model on GPU",
            "estimatedNeedBytes": estimated_need,
            "estimatedKvBytes": kv_bytes,
            "recommendedContext": context_length,
            "recommendedGpuLayers": 32,
            "availBytes": avail_phys_bytes,
            "availVramBytes": None,
            "memoryBreakdown": ram_breakdown,
        }

    if gpu_need <= vram_budget and ram_kv <= ram_headroom:
        return {
            "tier": "comfortable",
            "offloadMode": "full_gpu",
            "label": (
                f"Fits on GPU ({gpu_text}), with {ctx_text} context in system RAM: slower than all on GPU"
                if kv_in_ram else f"Fits on GPU with {ctx_text} context ({need_text})"
            ),
            "estimatedNeedBytes": estimated_need,
            "estimatedKvBytes": kv_bytes,
            "recommendedContext": context_length,
            "recommendedGpuLayers": 99,
            "availBytes": avail_phys_bytes,
            "availVramBytes": usable_vram,
            "memoryBreakdown": {
                "vramBytes": gpu_need,
                "modelVramBytes": max(0, estimated_need - kv_bytes - extra_vram),
                "drafterVramBytes": extra_vram,
                "kvVramBytes": gpu_kv,
                "ramBytes": ram_kv,
                "vramBudgetBytes": vram_budget,
                "isMoe": moe_active,
                "drafterBytes": extra_vram,
            },
        }

    if gpu_need <= usable_vram and ram_kv <= ram_headroom:
        return {
            "tier": "tight",
            "offloadMode": "full_gpu",
            "label": (
                f"Close fit on GPU ({gpu_text}), with {ctx_text} context in system RAM: slower than all on GPU, "
                "close other GPU apps for best speed"
                if kv_in_ram else
                f"Nearly fits with {ctx_text} context ({need_text}): a few layers may run from system RAM "
                "unless other GPU apps are closed"
            ),
            "estimatedNeedBytes": estimated_need,
            "estimatedKvBytes": kv_bytes,
            "recommendedContext": context_length,
            "recommendedGpuLayers": 99,
            "availBytes": avail_phys_bytes,
            "availVramBytes": usable_vram,
            "memoryBreakdown": {
                "vramBytes": gpu_need,
                "modelVramBytes": max(0, estimated_need - kv_bytes - extra_vram),
                "drafterVramBytes": extra_vram,
                "kvVramBytes": gpu_kv,
                "ramBytes": ram_kv,
                "vramBudgetBytes": vram_budget,
                "isMoe": moe_active,
                "drafterBytes": extra_vram,
            },
        }

    # MoE CPU-expert offload (--moe-cache-fit / --cpu-moe): attention, KV, and hot weights stay on GPU.
    if moe_active:
        share = 0.04 if architecture == "qwen3moe" else _MOE_GPU_SHARE
        non_expert = int(weight_bytes * share)
        moe_vram = non_expert + gpu_kv + runtime_overhead + extra_vram
        moe_ram = weight_bytes - non_expert + ram_kv
        if moe_vram <= vram_budget and moe_ram <= ram_headroom:
            return {
                "tier": "tight",
                "offloadMode": "partial_offload",
                "label": (
                    f"MoE experts in system RAM ({ctx_text} context {'in system RAM too' if kv_in_ram else 'on GPU'}): "
                    "slower than full GPU"
                ),
                "estimatedNeedBytes": estimated_need,
                "estimatedKvBytes": kv_bytes,
                "recommendedContext": context_length,
                "recommendedGpuLayers": 99,
                "availBytes": avail_phys_bytes,
                "availVramBytes": usable_vram,
                "memoryBreakdown": {
                    "vramBytes": moe_vram,
                    "modelVramBytes": non_expert + runtime_overhead,
                    "drafterVramBytes": extra_vram,
                    "kvVramBytes": gpu_kv,
                    "ramBytes": moe_ram,
                    "vramBudgetBytes": vram_budget,
                    "isMoe": True,
                    "drafterBytes": extra_vram,
                },
            }

    # Partial GPU offload: spill remainder to available system RAM only if system RAM can hold it.
    # A layer that runs from system RAM keeps its share of the conversation there too.
    spill_bytes = max(0, estimated_need - min(vram_budget, gpu_need))
    total_layers = layer_count or (32 if param_b <= 9 else (40 if param_b <= 15 else (64 if param_b <= 35 else 80)))
    vram_for_layers = max(0, vram_budget - runtime_overhead - extra_vram)
    gpu_fraction = max(0.0, min(0.95, vram_for_layers / max(1, weight_bytes + gpu_kv)))
    est_layers = max(0, min(total_layers - 1, int(total_layers * gpu_fraction)))
    pct = int(round((est_layers / max(1, total_layers)) * 100))

    if spill_bytes <= ram_headroom:
        _vram_total = min(vram_budget, gpu_need)
        _drafter_vram = min(_vram_total, extra_vram)
        _kv_vram = min(_vram_total - _drafter_vram, int(gpu_kv * gpu_fraction))
        _model_vram = _vram_total - _drafter_vram - _kv_vram
        return {
            "tier": "tight",
            "offloadMode": "partial_offload",
            "label": (
                f"Partly on GPU (~{pct}% of layers at {ctx_text} context), rest in system RAM: slower than full GPU"
                if est_layers >= 4
                else f"Runs almost entirely from system RAM ({need_text} needed at {ctx_text} context): slow"
            ),
            "estimatedNeedBytes": estimated_need,
            "estimatedKvBytes": kv_bytes,
            "recommendedContext": context_length,
            "recommendedGpuLayers": est_layers,
            "availBytes": avail_phys_bytes,
            "availVramBytes": usable_vram,
            "memoryBreakdown": {
                "vramBytes": _vram_total,
                "modelVramBytes": _model_vram,
                "drafterVramBytes": _drafter_vram,
                "kvVramBytes": _kv_vram,
                "ramBytes": spill_bytes,
                "vramBudgetBytes": vram_budget,
                "isMoe": moe_active,
                "drafterBytes": extra_vram,
            },
        }

    too_big_vram = min(vram_budget, estimated_need)
    too_big_drafter = min(extra_vram, too_big_vram)
    too_big_kv = min(gpu_kv, too_big_vram - too_big_drafter)
    return {
        "tier": "exceeds",
        "offloadMode": "exceeds",
        "label": f"Too big for this PC ({need_text} needed; {usable_vram / gib:.0f} GiB GPU plus safe system RAM)",
        "estimatedNeedBytes": estimated_need,
        "estimatedKvBytes": kv_bytes,
        "recommendedContext": min(context_length, 4096),
        "recommendedGpuLayers": est_layers,
        "availBytes": avail_phys_bytes,
        "availVramBytes": usable_vram,
        "memoryBreakdown": {
            "vramBytes": too_big_vram,
            "modelVramBytes": too_big_vram - too_big_drafter - too_big_kv,
            "drafterVramBytes": too_big_drafter,
            "kvVramBytes": too_big_kv,
            "ramBytes": spill_bytes,
            "vramBudgetBytes": vram_budget,
            "isMoe": moe_active,
            "drafterBytes": extra_vram,
        },
    }

# One line per device from `llama fit-params --fit-print on`: MiB for the model, its context and working space.
_FIT_PRINT_RE = re.compile(r"^(\S+) (\d+) (\d+) (\d+)\s*$", re.MULTILINE)


def _fit_print_gpu_bytes(binary: str, model_path: str, context: int) -> int | None:
    try:
        proc = subprocess.run(
            [binary, "fit-params", "--model", model_path, "--ctx-size", str(context), "--fit-print", "on"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30, check=False,
            stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    used = sum(
        sum(int(v) for v in amounts) for device, *amounts in _FIT_PRINT_RE.findall(proc.stdout) if device != "Host"
    )
    return used * 1024 * 1024 or None


def measured_gpu_need(binary: str, model_path: str, model_context: int) -> Callable[[int], int] | None:
    """GPU bytes by context for a downloaded model, from two llama measurements (context memory grows evenly)."""
    low, high = min(4096, model_context), min(32_768, model_context)
    at_low = _fit_print_gpu_bytes(binary, model_path, low)
    at_high = _fit_print_gpu_bytes(binary, model_path, high) if high > low else at_low
    if not at_low or not at_high:
        return None
    per_token = (at_high - at_low) / (high - low) if high > low else 0.0
    return lambda context: int(at_low + per_token * (context - low))


# Below four bits answers get noticeably worse, so a smaller version is offered but never suggested.
_LOW_BITS_RE = re.compile(r"Q[1-3]_")
# Q4 already scores about as well as Q5, Q6 or Q8 on tasks, so a larger level is suggested only when it still leaves
# room for a long chat and a drafter. Q8 is slower for no measured gain: (level, context it must leave), in this order.
_GPU_LEVELS = (("6", 65_536), ("5", 65_536), ("4", 24_576), ("4", 16_384))
# Small models lose more at Q4 (arXiv 2612.47715: 3% of answers at 1.5B, 1% at 8B, under 1% at Q6), so they step up
# sooner; and Q4_K_S costs several of them 3-6% that Q4_K_M does not (arXiv 2610.04403).
_SMALL_MODEL_BILLIONS = 5
_SMALL_MODEL_LEVELS = (("6", 32_768), ("5", 32_768), *_GPU_LEVELS[2:])
_K_QUANT_RE = re.compile(r"(?:UD-)?Q([456])_K(?:_(S|M|L|XL))?")
# llama.cpp removed these ("use Q4_0 with runtime repacking"), so files in them no longer load.
_REMOVED_FORMATS_RE = re.compile(r"Q4_0_[48]_[48]", re.IGNORECASE)
# Less context than this runs out quickly with web pages or files in the chat.
_USABLE_CONTEXT = 16_384


def recommended_precision(
    variants: list[dict[str, object]], *, runtime_id: str, gpu_total_bytes: int | None, model_context: int | None = None,
    param_billions: float | None = None,
) -> str | None:
    """The version to try first: on an NVIDIA card Q4, or Q5 or Q6 when there is plenty of room; else the usual Q4.

    None when only low-bit versions fit."""
    usual = [v for v in variants if v["memoryFit"]["tier"] != "exceeds" and not _LOW_BITS_RE.search(v["precision"])]
    small = bool(param_billions and param_billions < _SMALL_MODEL_BILLIONS)
    if runtime_id == "llama-cuda" and gpu_total_bytes:
        for level, wanted in _SMALL_MODEL_LEVELS if small else _GPU_LEVELS:
            at_level = {
                match[2] or "M": v for v in usual
                if (match := _K_QUANT_RE.fullmatch(v["precision"])) and match[1] == level
                and not (small and match[2] == "S")
                and v["memoryFit"]["tier"] == "comfortable"
                and int(v["memoryFit"].get("recommendedContext") or 0) >= min(wanted, model_context or wanted)
            }
            standard, dynamic = at_level.get("M"), at_level.get("XL")
            # Unsloth's dynamic XL is a little closer to the original, but at Q6 it is much bigger for almost nothing.
            if dynamic and (not standard or dynamic["modelBytes"] <= standard["modelBytes"] * 1.1):
                return dynamic["precision"]
            if at_level:
                return (standard or max(at_level.values(), key=lambda v: v["modelBytes"]))["precision"]
        # A larger quant may trigger expert offload where a smaller one fills
        # the card with weights and leaves only a few thousand tokens.
        enough = min(_USABLE_CONTEXT, model_context or _USABLE_CONTEXT)
        usable = [
            v for v in usual if _K_QUANT_RE.fullmatch(v["precision"])
            and v["memoryFit"].get("recommendedGpuLayers") == 99
            and v["memoryFit"].get("recommendedContext", 0) >= enough
        ]
        if any(v["memoryFit"].get("offloadMode") == "partial_offload" for v in usable):
            usual = usable
        else:
            # A Q4_0 that leaves room for chat on the GPU is better than a K
            # quant that forces a short context or ordinary layer offload.
            q4_0 = next((v for v in usual if v["precision"] == "Q4_0"
                         and v["memoryFit"].get("tier") == "comfortable"
                         and v["memoryFit"].get("offloadMode") == "full_gpu"
                         and v["memoryFit"].get("recommendedContext", 0) >= enough), None)
            if q4_0 and not usable:
                return q4_0["precision"]
    names = [v["precision"] for v in usual]
    order = ("Q4_K_M", "UD-Q4_K_XL", "Q4_K_S", "Q4_0")
    if runtime_id in {"geniex", "llama-opencl"}:
        order = ("Q4_0", *order)
    for name in order:
        if name in names:
            return name
    return min(usual, key=lambda v: v["modelBytes"])["precision"] if usual else None


def recommended_drafter(variant: dict[str, object], drafters: list[dict[str, object]]) -> str | None:
    """Only recommend a bundled drafter that leaves room for this variant."""
    drafters = [d for d in drafters if d.get("source") == "model"]  # others are listed, not recommended
    auto = next((d for d in drafters if d.get("installed") and d.get("automatic")), None)
    if not drafters:
        return None
    first = str((auto or drafters[0])["id"])
    alone, beside = variant["memoryFit"], variant["withDrafter"][first]["memoryFit"]
    # A drafter that moves layers off the GPU, or leaves little room to chat, costs more than it gains.
    enough = min(_USABLE_CONTEXT, int(alone["recommendedContext"] or 0))
    keeps = enough > 0 and beside["tier"] in ("comfortable", "tight") and all(
        beside[key] == alone[key] for key in ("tier", "offloadMode")
    ) and int(beside["recommendedContext"] or 0) >= enough
    return first if keeps else None


def _coding_fit(
    mem_fit: dict[str, object],
    model_context_length: int | None,
    *,
    is_llama: bool,
    fit_at: Callable[[int], dict[str, object]],
) -> dict[str, str]:
    """Rate how well this variant fits coding agents (which need 24K+ minimum and 32K+ comfortably)."""
    tier = str(mem_fit.get("tier") or "unknown")
    if tier == "unknown":
        return {"tier": "unknown", "label": "Unknown"}
    if isinstance(model_context_length, int) and 0 < model_context_length < 24_576:
        return {"tier": "exceeds", "label": "Too short (<24K max)"}
    ctx = int(mem_fit.get("recommendedContext") or 0)
    offload = str(mem_fit.get("offloadMode") or "")
    ctx_k = f"{ctx // 1024}K" if ctx % 1024 == 0 else f"~{round(ctx / 1024)}K"
    if not is_llama:
        # GenieX (ARM64) shares system RAM; 32K+ fits comfortably when the variant fits comfortably at 32K.
        fit_32k = fit_at(32_768)
        if fit_32k.get("tier") == "comfortable":
            return {"tier": "comfortable", "label": "Good (32K+)"}
        if fit_at(24_576).get("tier") != "exceeds":
            return {"tier": "tight", "label": "Tight (24K; 32K+ ideal)"}
        return {"tier": "exceeds", "label": "Too tight (<24K)"}
    if offload == "full_gpu" and ctx >= 32_768:
        return {"tier": "comfortable", "label": f"Good ({ctx_k} on GPU)"}
    if offload == "full_gpu" and ctx >= 24_576:
        return {"tier": "tight", "label": f"Tight ({ctx_k} on GPU; 32K+ ideal)"}
    fit_32k = fit_at(32_768)
    if offload == "cpu_only" and fit_32k.get("tier") == "comfortable":
        return {"tier": "tight", "label": "CPU only at 32K+ (slow)"}
    if fit_32k.get("tier") != "exceeds":
        return {"tier": "tight", "label": "Needs RAM spill for 32K+ (slower)"}
    return {"tier": "exceeds", "label": "Too large for 32K+"}


# On the NPU a model whose output layer shares its input embedding takes this much more than its file: GenieX 0.14 on a
# Snapdragon X measured 0.49 GiB for both Ministral 3 3B Q5_K_M and Qwen3.5 2B Q4_K_M, and nothing for Granite 4.2 3B.
GENIEX_SHARED_EMBEDDING_BYTES = 512 * 1024**2


def _geniex_gguf_fit(
    load_bytes: int,
    avail_bytes: int,
    total_bytes: int,
    model_context_length: int | None,
    repo_name: str,
    quant: str,
    architecture: str,
    param_billions: float | None,
    model_shape: dict[str, int] | None,
) -> dict[str, object]:
    """The context GenieX chat will pick for a GGUF: the most of the model's own that fits free memory."""
    if model_shape and not model_shape["embeddingParams"]:
        load_bytes += GENIEX_SHARED_EMBEDDING_BYTES

    def fit_at(context: int) -> dict[str, object]:
        # The NPU, GPU and CPU share system memory, so llama.cpp's CPU sizing applies.
        return estimate_llama_fit(
            load_bytes,
            runtime_id="llama-cpu",
            avail_phys_bytes=avail_bytes,
            total_phys_bytes=total_bytes,
            context_length=context,
            model_name=repo_name,
            quant=quant,
            architecture=architecture,
            param_billions=param_billions,
            model_shape=model_shape,
            slots=1,
            geniex_compute="npu",
        )

    context = chat_context_for_memory(model_context_length or 8192, fit_at)
    fit = dict(fit_at(context))
    gib = 1024 * 1024 * 1024
    ctx_text = f"{context // 1024}K" if context % 1024 == 0 else f"~{round(context / 1024)}K"
    need_text = f"~{int(fit['estimatedNeedBytes'] or 0) / gib:.1f} GiB"
    fit["label"] = {
        "comfortable": f"Fits in free memory with {ctx_text} context ({need_text})",
        "tight": f"Tight in free memory with {ctx_text} context ({need_text}): close other apps",
    }.get(str(fit["tier"]), f"Likely too big for free memory ({need_text} needed at {ctx_text} context)")
    return fit


def analyze_hf_siblings(
    siblings: list[dict[str, object]],
    *,
    avail_bytes: int,
    total_bytes: int,
    runtime_id: str = "geniex",
    env_report: dict[str, object] | None = None,
    repo_name: str = "",
    architecture: str = "",
    param_billions: float | None = None,
    model_shape: dict[str, int] | None = None,
    model_context_length: int | None = None,
    measured: dict[str, Callable[[int], int]] | None = None,
    drafters: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    """Group GGUF files (including split shards and projectors) and score quant fit, alone and with each drafter."""
    projectors: list[dict[str, object]] = []
    by_dir_quant: dict[tuple[str, str], dict[str, object]] = {}

    for sib in siblings:
        if not isinstance(sib, dict):
            continue
        rfilename = str(sib.get("rfilename") or "")
        if not rfilename.lower().endswith(".gguf") or _REMOVED_FORMATS_RE.search(rfilename):
            continue
        lfs = sib.get("lfs") if isinstance(sib.get("lfs"), dict) else {}
        size = int(sib.get("size") or lfs.get("size") or 0)
        oid = str(lfs.get("oid") or "").strip() or None

        if "mmproj" in Path(rfilename).name.lower():
            projectors.append({"file": rfilename, "sizeBytes": size, "oid": oid})
            continue
        if is_supplement_gguf(rfilename):
            # Projectors, drafters, LoRAs, adapters, imatrix, and vocab files are not standalone models.
            continue

        rel = rfilename.replace("\\", "/")
        parent_dir = str(Path(rel).parent).replace("\\", "/")
        if parent_dir == ".":
            parent_dir = ""
        quant = _detect_quant_tag(rel)
        entry = by_dir_quant.setdefault(
            (parent_dir, quant),
            {
                "precision": quant,
                "parentDir": parent_dir,
                "files": [],
                "fileDetails": [],
                "modelBytes": 0,
                "splitCount": 0,
            },
        )
        entry["files"].append(rfilename)
        entry["fileDetails"].append({"file": rfilename, "sizeBytes": size, "oid": oid})
        entry["modelBytes"] = int(entry["modelBytes"]) + size
        entry["splitCount"] = len(entry["files"])

    # Avoid summing duplicate copies across subfolders (e.g. recompute/archive dirs); prefer shallowest path.
    grouped: dict[str, dict[str, object]] = {}
    for (parent_dir, quant), entry in sorted(
        by_dir_quant.items(),
        key=lambda kv: (0 if not kv[0][0] else len(kv[0][0].split("/")), kv[0][0].lower(), kv[0][1]),
    ):
        grouped.setdefault(quant, entry)

    # If a VLM repo has projectors, pick the smallest/F16 projector conservatively for total RAM/disk estimate.
    best_projector = min(projectors, key=lambda p: int(p["sizeBytes"]) or 10**18) if projectors else None
    projector_bytes = int(best_projector["sizeBytes"]) if best_projector else 0

    is_llama = runtime_id in {"llama-cuda", "llama-opencl", "llama-cpu"}
    nv_gpu = None
    if is_llama and env_report:
        gpus = env_report.get("gpus") if isinstance(env_report.get("gpus"), list) else []
        nv_gpu = next((g for g in gpus if isinstance(g, dict) and g.get("vendor") == "nvidia"), None)

    variants: list[dict[str, object]] = []
    for entry in grouped.values():
        quant = str(entry["precision"])
        model_bytes = int(entry["modelBytes"])
        total_download_bytes = model_bytes + projector_bytes
        usable = min(_USABLE_CONTEXT, model_context_length or _USABLE_CONTEXT)
        if is_llama:
            compat = _classify_llama_gguf_compatibility(quant, runtime_id)
            # Rate against what the GPU has free without a model, not what a loaded one or other apps leave right now.
            # llama serve sets the vision projector's memory aside before it sizes the context.
            gpu_total = (nv_gpu or {}).get("totalVramBytes") if nv_gpu else None
            need_at = (measured or {}).get(quant)
            # llama fit-params counts scores for a whole 512-token batch; llama serve keeps only one row per reply.
            batch_scores = 512 * 4 * int((model_shape or {}).get("vocabSize") or 0)
            is_moe = bool((model_shape and model_shape.get("isMoe")) or re.search(r"-A\d+B\b|moe", repo_name, re.IGNORECASE))
            def fit_at(
                context: int, size: int = total_download_bytes, q: str = quant, mb: int = model_bytes, need=need_at,
                drafter_bytes: int = 0,
            ) -> dict[str, object]:
                return estimate_llama_fit(
                    size,
                    runtime_id=runtime_id,
                    avail_phys_bytes=avail_bytes,
                    total_phys_bytes=total_bytes,
                    total_vram_bytes=gpu_total,
                    free_vram_bytes=usable_gpu_bytes(nv_gpu),
                    context_length=context,
                    model_name=repo_name,
                    quant=q,
                    architecture=architecture,
                    param_billions=param_billions,
                    model_shape=model_shape,
                    # Embedding share applies to the weights only, not the vision projector.
                    param_count=int(param_billions * 1e9 * size / mb) if param_billions and mb else None,
                    measured_need_bytes=need(context) - batch_scores + projector_bytes if need else None,
                    extra_vram_bytes=drafter_bytes,
                    is_moe=is_moe,
                )

            def rate(at: Callable[[int], dict[str, object]]) -> tuple[dict[str, object], dict[str, str]]:
                if runtime_id == "llama-cuda":
                    # Rate at the largest context that keeps the model on the GPU, up to the model's own maximum,
                    # as llama serve fits it.
                    largest = model_context_length or 262_144
                    fit = at(cuda_auto_context(largest, at, is_moe))
                else:
                    largest = model_context_length or 32_768
                    fit = at(
                        gpu_chat_context(largest, at, is_moe) if runtime_id == "llama-opencl"
                        else chat_context_for_memory(largest, at)
                    )
                return fit, _coding_fit(fit, model_context_length, is_llama=True, fit_at=at)

            mem_fit, coding_fit = rate(fit_at)
            # A drafter takes memory from the conversation, so the fit beside it is worked out again.
            with_drafter = {}
            for drafter in drafters or []:
                fit, coding = rate(partial(fit_at, drafter_bytes=int(drafter.get("memoryBytes") or 0)))
                with_drafter[str(drafter["id"])] = {"memoryFit": fit, "codingFit": coding}
            usable_fit = fit_at(usable)
        else:
            compat = _classify_gguf_compatibility(quant)
            with_drafter = {}
            # GenieX loads a vision model's projector with the weights.
            mem_fit = _geniex_gguf_fit(
                total_download_bytes, avail_bytes, total_bytes, model_context_length, repo_name, quant, architecture,
                param_billions, model_shape,
            )
            coding_fit = _coding_fit(
                mem_fit,
                model_context_length,
                is_llama=False,
                fit_at=lambda ctx: _geniex_gguf_fit(
                    total_download_bytes, avail_bytes, total_bytes, ctx, repo_name, quant, architecture,
                    param_billions, model_shape,
                ),
            )
            usable_fit = _geniex_gguf_fit(
                total_download_bytes, avail_bytes, total_bytes, usable, repo_name, quant, architecture,
                param_billions, model_shape,
            )

        variants.append(
            {
                "precision": quant,
                "files": sorted(entry["files"]),
                "fileDetails": sorted(entry["fileDetails"], key=lambda d: str(d["file"])),
                "splitCount": entry["splitCount"],
                "isSplit": entry["splitCount"] > 1,
                "modelBytes": model_bytes,
                "projectorBytes": projector_bytes,
                "totalBytes": total_download_bytes,
                "compatibility": compat,
                "memoryFit": mem_fit,
                "codingFit": coding_fit,
                "withDrafter": with_drafter,
                # Even if the longest context that fits is a tight one, a usable context may fit with room to spare.
                "fitsUsableContext": usable_fit["tier"] == "comfortable" and usable_fit["recommendedContext"] == usable,
                "measured": bool(measured and quant in measured),
            }
        )

    tier_weight = {"comfortable": 0, "tight": 1, "exceeds": 2, "unknown": 3}
    variants.sort(
        key=lambda v: (
            v["compatibility"]["rank"],
            tier_weight.get(v["memoryFit"]["tier"], 3),
            v["totalBytes"],
        )
    )
    best = recommended_precision(
        variants, runtime_id=runtime_id, gpu_total_bytes=(nv_gpu or {}).get("totalVramBytes") if nv_gpu else None,
        model_context=model_context_length, param_billions=param_billions,
    )
    for variant in variants:
        variant["recommended"] = variant["precision"] == best
    return {"projectors": projectors, "bestProjector": best_projector, "variants": variants}

def _for_server_slots(need: Callable[[int], int], name: str, meta: dict[str, object]) -> Callable[[int], int]:
    """fit-params measures one slot; add what llama serve's other three need."""
    def kv(context: int, slots: int) -> int:
        return _estimate_kv_cache_bytes(
            _infer_param_billions(name, None, ""), context, architecture=str(meta.get("architecture") or ""),
            layer_count=meta.get("blockCount"), head_count_kv=meta.get("headCountKv"),
            global_head_count_kv=meta.get("globalHeadCountKv"), head_dim_k=meta.get("headDimK"),
            head_dim_v=meta.get("headDimV"), model_name=name, attention_layers=meta.get("attentionLayers"), slots=slots,
        )
    return lambda context: need(context) + kv(context, 4) - kv(context, 1)


def _measure_downloaded(
    repo_id: str, siblings: list[dict[str, object]], env_report: dict[str, object] | None, model_context: object
) -> dict[str, Callable[[int], int]]:
    """llama's own memory figures for the versions of this repository already on this PC."""
    from app.environment import find_llama_binary
    from app.runtimes.llamacpp_store import inspect_hf_cache_entry

    binary = find_llama_binary()
    if not binary or not isinstance(model_context, int) or model_context <= 0:
        return {}
    names = (str(s.get("rfilename") or "") for s in siblings if isinstance(s, dict))
    quants = {_detect_quant_tag(n) for n in names if n.lower().endswith(".gguf") and not is_supplement_gguf(n)}
    measured: dict[str, Callable[[int], int]] = {}
    for quant in quants:
        entry = inspect_hf_cache_entry(f"{repo_id}:{quant}")
        need = measured_gpu_need(str(binary), str(entry["entryPath"]), model_context) if entry else None
        if need:
            measured[quant] = _for_server_slots(need, repo_id, entry.get("ggufMeta") or {})
    return measured


def inspect_hf_repo(
    repo_id: str,
    *,
    runtime_id: str = "geniex",
    env_report: dict[str, object] | None = None,
    hf_cache_dir: Path | None = None,
    memory: dict[str, int] | None = None,
) -> dict[str, object]:
    """Inspect a Hugging Face GGUF repository and annotate quant recommendations.

    memory: RAM to judge against (default: what is free now), so a loaded model can be left out.
    """
    clean_repo = (repo_id or "").strip().strip("/")
    if "/" not in clean_repo:
        raise ModelActionError("Repository must be in '<owner>/<repo>' format.")

    encoded_repo = urllib.parse.quote(clean_repo, safe="/")
    data = _hf_get_json(f"{_HF_API_BASE}/models/{encoded_repo}?blobs=true")
    if not isinstance(data, dict):
        raise ModelActionError("Unexpected response from Hugging Face.")

    siblings = data.get("siblings") or []
    gguf_info = data.get("gguf") if isinstance(data.get("gguf"), dict) else {}
    gguf_arch = str(gguf_info.get("architecture") or "")
    gguf_total = gguf_info.get("total")
    param_b = (float(gguf_total) / 1_000_000_000) if isinstance(gguf_total, (int, float)) and gguf_total > 0 else None
    # The base model's published config gives the exact KV cache size (one more request to Hugging Face).
    model_shape = fetch_model_shape(clean_repo, data.get("cardData"), slots=1 if runtime_id == "geniex" else 4)
    gguf_ctx = gguf_info.get("context_length")
    mem = memory or get_memory_info()
    measured = (
        _measure_downloaded(clean_repo, siblings, env_report, gguf_ctx)
        if runtime_id == "llama-cuda" else {}
    )
    repo_drafters: list[dict[str, object]] = []
    if runtime_id in {"llama-cuda", "llama-opencl", "llama-cpu"}:
        from app.api import drafters as drafters_api
        from app.runtimes.llamacpp_store import llama_hf_cache_dir

        cache_dir = hf_cache_dir or llama_hf_cache_dir()
        hub_entry = {"name": clean_repo, "source": "hf_cache"}
        try:
            all_drafters = drafters_api.search(hub_entry, cache_dir, repo_info=data)
        except ModelActionError:
            all_drafters = drafters_api.known(hub_entry, cache_dir)
        repo_drafters = [dict(d) for d in all_drafters if d.get("repo") and d.get("file")]

    analyzed = analyze_hf_siblings(
        siblings,
        avail_bytes=mem["availBytes"],
        total_bytes=mem["totalBytes"],
        runtime_id=runtime_id,
        env_report=env_report,
        repo_name=clean_repo,
        architecture=gguf_arch,
        param_billions=param_b,
        model_shape=model_shape,
        model_context_length=int(gguf_ctx) if isinstance(gguf_ctx, int) and gguf_ctx > 0 else None,
        measured=measured,
        drafters=repo_drafters,
    )
    if not analyzed["variants"]:
        raise ModelActionError(f"No .gguf files found in '{clean_repo}'.")
    for variant in analyzed["variants"]:
        variant["recommendedDrafter"] = recommended_drafter(variant, repo_drafters)
    opens_on = next((v for v in analyzed["variants"] if v["recommended"]), analyzed["variants"][0])
    for drafter in repo_drafters:
        drafter["recommended"] = drafter["id"] == opens_on["recommendedDrafter"]

    if runtime_id == "llama-cuda":
        gpus = (env_report or {}).get("gpus") or []
        nv = next((g for g in gpus if isinstance(g, dict) and g.get("vendor") == "nvidia"), {})
        total_vram = nv.get("totalVramBytes")
        budget = cuda_fit_budget(total_vram, usable_gpu_bytes(nv) or 0)
        gpu_text = f"about {budget / 1024**3:.1f} GiB of GPU memory" if total_vram else "available GPU memory"
        advisor_note = (
            f"Estimates use {gpu_text} after allowing for Windows and llama's reserve. They include "
            "the model, any vision file, its context memory and working space, at the most context that keeps it fully on the GPU, "
            "up to the model's own maximum. Other apps using GPU memory leave less; llama serve sets the "
            "final size when it loads. Q4_K_M is usually the best balance; a model partly in system RAM runs slower."
        )
    elif runtime_id == "llama-opencl":
        advisor_note = (
            "Estimates use current free shared system RAM (Adreno GPU and CPU share the 16 GB pool without double-counting) "
            "and include weights, KV cache, and runtime overhead. Q4_0 is preferred for Adreno OpenCL performance; "
            "Q4_K_M is preferred for quality-per-bit."
        )
    elif runtime_id == "llama-cpu":
        advisor_note = (
            "Estimates include weights + KV cache + CPU runtime buffer against current free system RAM. "
            "Q4_K_M or Q4_0 in compact 1B-8B models gives the best CPU responsiveness."
        )
    else:
        advisor_note = (
            "Memory estimates use the memory free without a model loaded (the NPU, GPU and CPU share it) and include the model, "
            "its context memory and working space, at the most context that fits, up to the model's own maximum; "
            "chat uses the same size. Closing other apps leaves more. "
            "Q4_0 is recommended as the starting point for Hexagon NPU."
        )

    card = data.get("cardData") if isinstance(data.get("cardData"), dict) else {}
    raw_base = card.get("base_model")
    base_models = [raw_base] if isinstance(raw_base, str) else [str(b) for b in (raw_base or []) if isinstance(b, str)]
    license_name = str(card.get("license_name") or card.get("license") or "").strip() or None

    return {
        "repo": clean_repo,
        "runtime": runtime_id,
        "gated": bool(data.get("gated", False)),
        "isVlm": len(analyzed["projectors"]) > 0,
        "isMoe": bool((model_shape and model_shape.get("isMoe")) or _MOE_NAME_RE.search(clean_repo)),
        "architecture": gguf_arch or None,
        "parameters": int(gguf_total) if isinstance(gguf_total, (int, float)) and gguf_total > 0 else None,
        "contextLength": int(gguf_ctx) if isinstance(gguf_ctx, int) and gguf_ctx > 0 else None,
        "license": license_name,
        "baseModels": base_models,
        "downloads": int(data.get("downloads") or 0),
        "likes": int(data.get("likes") or 0),
        "updatedAt": str(data.get("lastModified") or "") or None,
        "projectors": analyzed["projectors"],
        "bestProjector": analyzed["bestProjector"],
        "variants": analyzed["variants"],
        "drafters": repo_drafters,
        "memory": mem,
        "runtimeAdvisorNote": advisor_note,
    }


# Without a graphics card of its own, a PC runs bigger models than this too slowly for everyday chat.
_SHARED_MEMORY_MAX_PARAMS = 9_500_000_000
# Any model on GenieX with 16 GB of RAM installed or less; Snapdragon PCs with more have 32 GB and up.
_GENIEX_16GB_MAX_PARAMS = 8_500_000_000
_RECOMMEND_TRIES = 4
# The 3 in "LFM3-1.7B", "Ministral-3-3B" or "granite-3.2-2b"; not a size (1.7B, E4B) or a date (2512).
_GENERATION_RE = re.compile(r"(?<![\d.])(\d{1,2})(?:\.\d+)?(?!\d|[\d.]*[BbMm](?![a-z]))")
# MiniCPM-o's model card runs it with its maker's own llama.cpp-omni, not the standard llama.cpp.
_OWN_BUILD_RE = re.compile(r"MiniCPM-o-", re.IGNORECASE)
# Models under this lose 8-19% of their word knowledge even at four bits (arXiv 2610.04403).
_RECOMMEND_MIN_PARAMS = 1_000_000_000


def recommend_hf_model(
    family: str,
    *,
    runtime_id: str,
    env_report: dict[str, object] | None = None,
    hf_cache_dir: Path | None = None,
    memory: dict[str, int] | None = None,
) -> dict[str, object] | None:
    """The family's model to try first here: official, current, widely used, and the largest that fits.

    Returns {"model": search row or None, "precision", "reason"}, or None when nothing can be said.
    """
    makers = _FAMILY_MAKERS.get(family)
    if not makers:
        return None
    gpus = (env_report or {}).get("gpus") or []
    gpu = next((g for g in gpus if isinstance(g, dict) and g.get("vendor") == "nvidia"), {})
    gpu_total = gpu.get("totalVramBytes")
    on_gpu = runtime_id == "llama-cuda"
    if on_gpu and not gpu_total:
        return None
    # Rough size of a 4-bit version, to choose what is worth inspecting; the inspection then decides.
    memory = memory or get_memory_info()
    ram = memory["availBytes"]
    room = cuda_fit_budget(gpu_total, usable_gpu_bytes(gpu) or 0) if on_gpu else ram
    small_geniex = runtime_id == "geniex" and memory["totalBytes"] <= 16 * 1024**3
    max_params = _GENIEX_16GB_MAX_PARAMS if small_geniex else _SHARED_MEMORY_MAX_PARAMS
    official = [
        r for r in search_hf_gguf(family, sort="downloads", limit=_SEARCH_FETCH_LIMIT)
        if r["officialMaker"] in makers and r["parameters"] and not r["gated"] and not r["private"]
    ]
    if not official:
        return None
    fitting = [
        r for r in official
        # A mixture-of-experts model runs well with its experts in system RAM.
        if r["parameters"] * 0.55 <= room + (ram if on_gpu and r["isMoe"] else 0)
        and (on_gpu or r["parameters"] <= max_params)
        and r["parameters"] >= _RECOMMEND_MIN_PARAMS
        and not _OWN_BUILD_RE.search(str(r["id"]))
    ]
    # Leave out earlier generations and little-used ones: within a year of the newest, a tenth of the most downloads.
    newest = max((str(r["createdAt"] or "") for r in fitting), default="")
    year_before = f"{int(newest[:4]) - 1}{newest[4:]}" if newest[:4].isdigit() else ""
    current = [r for r in fitting if str(r["createdAt"] or "") >= year_before]
    # Only models of its size or smaller count: a hit too big for this PC must not hide the ones that fit.
    def little_used(row: dict[str, object]) -> bool:
        return row["downloads"] < max(r["downloads"] for r in current if r["parameters"] <= row["parameters"] * 1.05) / 10
    # Within 5% in size: the most downloaded copy of the same model goes first, but a newer model before an older one.
    def before(row: dict[str, object], other: dict[str, object]) -> bool:
        if not row["baseModel"] or row["baseModel"] != other["baseModel"]:
            days = [date.fromisoformat(str(r["createdAt"] or "1970-01-01")[:10]).toordinal() for r in (row, other)]
            if abs(days[0] - days[1]) > 60:
                return days[0] > days[1]
        return row["downloads"] > other["downloads"]

    # A new generation (LFM3 after LFM2.5) goes before a bigger model of an earlier one: LFM3 1.7B outscores LFM2.5 2.6B on
    # its model card; LFM3 Omni 2B beat LFM2.5 8B-A1B in our bench on a 4 GB card. Not when both came out together.
    def newer_generation(row: dict[str, object], other: dict[str, object]) -> bool:
        new, old = (_GENERATION_RE.search(str(r["id"]).split("/")[-1]) for r in (row, other))
        days = [date.fromisoformat(str(r["createdAt"] or "1970-01-01")[:10]).toordinal() for r in (row, other)]
        return bool(new and old and int(new[1]) > int(old[1]) and days[0] - days[1] > 60 and row["downloads"] * 10 >= other["downloads"])

    ranked: list[dict[str, object]] = []
    for row in sorted((r for r in current if not little_used(r)), key=lambda r: (-r["parameters"], -r["downloads"])):
        same = [
            i for i, r in enumerate(ranked)
            if newer_generation(row, r) or (r["parameters"] <= row["parameters"] * 1.05 and before(row, r))
        ]
        ranked.insert(same[0] if same else len(ranked), row)

    label = family.upper() if family in ("glm", "lfm") else {"deepseek": "DeepSeek", "minicpm": "MiniCPM"}.get(family, family.title())
    place = f"your {gpu_total / 1024**3:.0f} GB graphics card" if on_gpu else "this PC's free memory"
    unsure = False
    tried: set[int] = set()
    for row in ranked:
        size = round(row["parameters"] / 5e8)
        if size in tried:
            continue
        if len(tried) == _RECOMMEND_TRIES:
            break
        tried.add(size)
        try:
            details = inspect_hf_repo(
                row["id"], runtime_id=runtime_id, env_report=env_report, hf_cache_dir=hf_cache_dir, memory=memory
            )
        except ModelActionError:
            unsure = True
            continue
        best = next((v for v in details["variants"] if v["recommended"] and _QUANT_RE.search(v["precision"])), None)
        fit = best["memoryFit"] if best else {}
        context = int(fit.get("recommendedContext") or 0)
        enough = min(_USABLE_CONTEXT, row["contextLength"] or _USABLE_CONTEXT)
        # Only the experts in system RAM (every layer still on the GPU) stays quick; an ordinary model split in two does not.
        split = fit.get("offloadMode") == "partial_offload" and fit.get("recommendedGpuLayers") == 99
        if on_gpu:
            fits = (split or (fit.get("tier") == "comfortable" and fit.get("offloadMode") == "full_gpu")) and context >= enough
        else:
            fits = bool(best and best["fitsUsableContext"])
            if fits and runtime_id == "geniex":
                # By GenieX's own estimate: a model with room for 32K goes before a bigger one that only just fits.
                fits = best["codingFit"]["tier"] == "comfortable"
        if not fits:
            continue
        # A smaller model of a new generation is not the largest one that fits.
        kind = "newest" if any(r["parameters"] > row["parameters"] and newer_generation(row, r) for r in ranked) else "largest current"
        reason = f"the {kind} official {label} model that fits {'fully on' if on_gpu else 'in'} {place}"
        if split:
            reason = f"the {kind} official {label} model that runs well on {place}, with part of it in system memory"
        if on_gpu:  # Elsewhere long prompts are slow however much fits, so no length is promised.
            reason += f", with room for long chats (about {round(context / 1000)}K tokens)"
        return {"model": row, "precision": best["precision"], "reason": f"{reason}."}
    if unsure:
        return None
    return {
        "model": None,
        "precision": None,
        "reason": f"No current official {label} model fits well in {place}. Bigger ones may still run, but slowly.",
    }
