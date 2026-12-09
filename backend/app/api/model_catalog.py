"""Model catalogs, Hugging Face inspection, and runtime fit estimates."""

from __future__ import annotations

import json
import os
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from app.api.geniex import find_geniex_binary, get_memory_info
from app.api.model_support import ModelActionError, _ANSI_RE, _resolve_hf_token

_HF_API_BASE = "https://huggingface.co/api"

_USER_AGENT = "GenieChatX/1.0"

_SPLIT_RE = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)

_QUANT_RE = re.compile(
    r"(?:^|[-_.])((?:UD-)?(?:IQ[1-4]_(?:XXS|XS|S|M|NL)|Q[2-8]_(?:K(?:_(?:S|M|L|XL))?|[01])|BF16|F16|F32))(?:[-_.]|$)",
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

def search_hf_gguf(query: str, *, limit: int = 12) -> list[dict[str, object]]:
    """Search Hugging Face for GGUF repositories."""
    clean = (query or "").strip()
    if not clean:
        raise ModelActionError("Search query cannot be empty.")
    params = urllib.parse.urlencode(
        {
            "search": clean,
            "filter": "gguf",
            "sort": "downloads",
            "direction": "-1",
            "limit": str(limit),
        }
    )
    data = _hf_get_json(f"{_HF_API_BASE}/models?{params}")
    if not isinstance(data, list):
        return []

    out: list[dict[str, object]] = []
    for item in data:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        out.append(
            {
                "id": str(item["id"]),
                "downloads": int(item.get("downloads") or 0),
                "likes": int(item.get("likes") or 0),
                "gated": bool(item.get("gated", False)),
                "private": bool(item.get("private", False)),
            }
        )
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

def _classify_gguf_compatibility(quant: str) -> dict[str, object]:
    q = quant.upper()
    if q == "Q4_0":
        return {
            "status": "npu_recommended",
            "label": "Recommended starting point for Hexagon NPU (Q4_0)",
            "rank": 0,
        }
    if q in {"Q4_1", "Q4_K_S", "Q4_K_M", "Q5_K_S", "Q5_K_M", "Q6_K", "Q8_0"}:
        return {
            "status": "gpu_cpu_supported",
            "label": "Compatible via llama.cpp (Adreno GPU / CPU; non-Q4_0)",
            "rank": 1 if "Q4" in q else 2,
        }
    if q.startswith("IQ") or q.startswith("UD-IQ"):
        return {
            "status": "gpu_cpu_supported",
            "label": "Importance-quantized GGUF (GPU / CPU)",
            "rank": 3,
        }
    return {
        "status": "heavy_or_unoptimized",
        "label": "Uncompressed / heavy precision (typically large for laptop NPU)",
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
    if q.startswith("IQ") or q.startswith("UD-IQ"):
        return {
            "status": "gpu_cpu_supported",
            "label": f"Importance-quantized GGUF ({target_label})",
            "rank": 2,
        }
    return {
        "status": "heavy_or_unoptimized",
        "label": f"Unquantized / very large precision for {target_label}",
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
    head_dim_k: int | None = None,
    head_dim_v: int | None = None,
    kv_type_k: str | None = None,
    kv_type_v: str | None = None,
    model_name: str = "",
) -> int:
    """Estimate runtime KV-cache (+ hybrid recurrent state) footprint in bytes."""
    ctx = max(1024, int(context_length or 4096))
    k_bpe = 1.0625 if str(kv_type_k or "").lower() == "q8_0" else 2.0
    v_bpe = 1.0625 if str(kv_type_v or "").lower() == "q8_0" else 2.0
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
        deltanet_state = max(0, eff_layers - full_layers) * 1_600_000
        return int(kv + deltanet_state)

    if arch.startswith(("lfm2", "lfm3")) or "lfm2" in name_l or "lfm3" in name_l:
        eff_layers = layers or (16 if param_b <= 2.0 else 24)
        full_layers = max(2, int(round(eff_layers * 0.35)))
        d_k = head_dim_k if isinstance(head_dim_k, int) and head_dim_k > 0 else 64
        d_v = head_dim_v if isinstance(head_dim_v, int) and head_dim_v > 0 else d_k
        kv_heads = head_count_kv if isinstance(head_count_kv, int) and head_count_kv > 0 else 8
        kv = full_layers * kv_heads * (d_k * k_bpe + d_v * v_bpe) * ctx
        return int(kv + (16 * 1024 * 1024))

    if arch in {"gemma3", "gemma4"} or "gemma-3" in name_l or "gemma-4" in name_l or "gemma3" in name_l or "gemma4" in name_l:
        eff_layers = layers or (26 if param_b <= 3.0 else (34 if param_b <= 5.0 else (48 if param_b <= 15.0 else 62)))
        global_layers = max(1, eff_layers // 6)
        local_layers = max(0, eff_layers - global_layers)
        d_k = head_dim_k if isinstance(head_dim_k, int) and head_dim_k > 0 else 256
        d_v = head_dim_v if isinstance(head_dim_v, int) and head_dim_v > 0 else d_k
        kv_heads = head_count_kv if isinstance(head_count_kv, int) and head_count_kv > 0 else (4 if param_b <= 5.0 else 8)
        kv = kv_heads * (d_k * k_bpe + d_v * v_bpe) * (global_layers * ctx + local_layers * min(ctx, 1024))
        return int(kv)

    if layers and isinstance(head_count_kv, int) and head_count_kv > 0:
        d_k = head_dim_k if isinstance(head_dim_k, int) and head_dim_k > 0 else 128
        d_v = head_dim_v if isinstance(head_dim_v, int) and head_dim_v > 0 else d_k
        return int(layers * head_count_kv * (d_k * k_bpe + d_v * v_bpe) * ctx)

    kv_scale = (k_bpe + v_bpe) / 4.0
    mb_per_1k = max(20.0, min(420.0, param_b * 12.0)) * kv_scale
    return int(mb_per_1k * (ctx / 1024.0) * 1024 * 1024)

def _probe_live_nvidia_free_vram() -> int | None:
    """Return current free VRAM in bytes for GPU[0] via nvidia-smi, or None if unavailable."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=1.5,
            creationflags=flags,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    first = next((ln.strip() for ln in proc.stdout.splitlines() if ln.strip()), "")
    try:
        mib = int(float(first))
    except ValueError:
        return None
    return mib * 1024 * 1024 if mib > 0 else None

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
    head_dim_k: int | None = None,
    head_dim_v: int | None = None,
    kv_type_k: str | None = None,
    kv_type_v: str | None = None,
) -> dict[str, object]:
    """Estimate VRAM + KV-cache + CPU/RAM offload fit for llama.cpp CUDA or CPU."""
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
    kv_bytes = _estimate_kv_cache_bytes(
        param_b,
        context_length,
        architecture=architecture,
        layer_count=layer_count,
        head_count_kv=head_count_kv,
        head_dim_k=head_dim_k,
        head_dim_v=head_dim_v,
        kv_type_k=kv_type_k,
        kv_type_v=kv_type_v,
        model_name=model_name,
    )
    weight_bytes = int(estimated_model_bytes * 1.015)
    if runtime_id == "llama-cuda":
        runtime_overhead = int((380 + min(260.0, (max(1024, context_length) / 1024.0) * 20.0)) * 1024 * 1024)
    else:
        runtime_overhead = 384 * 1024 * 1024
    estimated_need = weight_bytes + kv_bytes + runtime_overhead
    ram_headroom = max(0, avail_phys_bytes - max(int(total_phys_bytes * 0.12), 1_500_000_000))

    if runtime_id == "llama-cpu":
        if estimated_need <= int(ram_headroom * 0.85):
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
        }

    # NVIDIA CUDA VRAM + partial CPU/RAM offload calculation
    usable_vram = free_vram_bytes if (free_vram_bytes is not None and free_vram_bytes > 0) else (total_vram_bytes or 0)
    vram_reserve = max(512 * 1024 * 1024, int((total_vram_bytes or usable_vram) * 0.08))
    vram_budget = max(0, usable_vram - (vram_reserve if free_vram_bytes is None else 256 * 1024 * 1024))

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
        }

    if estimated_need <= int(vram_budget * 0.92):
        return {
            "tier": "comfortable",
            "offloadMode": "full_gpu",
            "label": f"Full GPU fit (~{estimated_need / (1024**3):.1f} GiB incl. {context_length} ctx KV cache)",
            "estimatedNeedBytes": estimated_need,
            "estimatedKvBytes": kv_bytes,
            "recommendedContext": context_length,
            "recommendedGpuLayers": 99,
            "availBytes": avail_phys_bytes,
            "availVramBytes": usable_vram,
        }

    if estimated_need <= usable_vram:
        return {
            "tier": "tight",
            "offloadMode": "full_gpu",
            "label": f"Tight GPU fit (~{estimated_need / (1024**3):.1f} GiB incl. {context_length} ctx KV cache; close GPU apps)",
            "estimatedNeedBytes": estimated_need,
            "estimatedKvBytes": kv_bytes,
            "recommendedContext": context_length if estimated_need <= vram_budget else min(context_length, 4096),
            "recommendedGpuLayers": 99,
            "availBytes": avail_phys_bytes,
            "availVramBytes": usable_vram,
        }

    # Partial GPU offload: spill remainder to available system RAM only if system RAM can hold it.
    spill_bytes = max(0, estimated_need - vram_budget)
    total_layers = layer_count or (32 if param_b <= 9 else (40 if param_b <= 15 else (64 if param_b <= 35 else 80)))
    vram_for_weights = max(0, vram_budget - kv_bytes - runtime_overhead)
    gpu_fraction = max(0.0, min(0.95, vram_for_weights / max(1, weight_bytes)))
    est_layers = max(0, min(total_layers - 1, int(total_layers * gpu_fraction)))
    pct = int(round((est_layers / max(1, total_layers)) * 100))

    if spill_bytes <= ram_headroom and est_layers >= 4:
        return {
            "tier": "tight",
            "offloadMode": "partial_offload",
            "label": (
                f"Partial GPU offload (~{pct}% layers on GPU, rest in system RAM): "
                "noticeably slower generation over PCIe"
            ),
            "estimatedNeedBytes": estimated_need,
            "estimatedKvBytes": kv_bytes,
            "recommendedContext": min(context_length, 4096),
            "recommendedGpuLayers": est_layers,
            "availBytes": avail_phys_bytes,
            "availVramBytes": usable_vram,
        }

    return {
        "tier": "exceeds",
        "offloadMode": "exceeds",
        "label": (
            f"Exceeds VRAM + safe RAM (~{estimated_need / (1024**3):.1f} GiB incl. KV cache vs "
            f"{usable_vram / (1024**3):.1f} GiB free VRAM)"
        ),
        "estimatedNeedBytes": estimated_need,
        "estimatedKvBytes": kv_bytes,
        "recommendedContext": min(context_length, 4096),
        "recommendedGpuLayers": est_layers,
        "availBytes": avail_phys_bytes,
        "availVramBytes": usable_vram,
    }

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
    live_free_vram_bytes: int | None = None,
) -> dict[str, object]:
    """Group GGUF files (including split shards and projectors) and score quant fit."""
    projectors: list[dict[str, object]] = []
    grouped: dict[str, dict[str, object]] = {}

    for sib in siblings:
        if not isinstance(sib, dict):
            continue
        rfilename = str(sib.get("rfilename") or "")
        if not rfilename.lower().endswith(".gguf"):
            continue
        lfs = sib.get("lfs") if isinstance(sib.get("lfs"), dict) else {}
        size = int(sib.get("size") or lfs.get("size") or 0)
        oid = str(lfs.get("oid") or "").strip() or None

        if "mmproj" in Path(rfilename).name.lower():
            projectors.append({"file": rfilename, "sizeBytes": size, "oid": oid})
            continue

        quant = _detect_quant_tag(rfilename)
        entry = grouped.setdefault(
            quant,
            {
                "precision": quant,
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

    # If a VLM repo has projectors, pick the smallest/F16 projector conservatively for total RAM/disk estimate.
    best_projector = min(projectors, key=lambda p: int(p["sizeBytes"]) or 10**18) if projectors else None
    projector_bytes = int(best_projector["sizeBytes"]) if best_projector else 0

    is_llama = runtime_id in {"llama-cuda", "llama-cpu"}
    nv_gpu = None
    rec_ctx = 4096
    if is_llama and env_report:
        gpus = env_report.get("gpus") if isinstance(env_report.get("gpus"), list) else []
        nv_gpu = next((g for g in gpus if isinstance(g, dict) and g.get("vendor") == "nvidia"), None)
        rec = env_report.get("recommendation") if isinstance(env_report.get("recommendation"), dict) else {}
        rec_ctx = int(rec.get("recommendedContext") or 4096)

    variants: list[dict[str, object]] = []
    for entry in grouped.values():
        quant = str(entry["precision"])
        model_bytes = int(entry["modelBytes"])
        total_download_bytes = model_bytes + projector_bytes
        if is_llama:
            compat = _classify_llama_gguf_compatibility(quant, runtime_id)
            eff_free_vram = (
                live_free_vram_bytes
                if live_free_vram_bytes is not None and live_free_vram_bytes > 0
                else (nv_gpu or {}).get("freeVramBytes")
            )
            mem_fit = estimate_llama_fit(
                total_download_bytes,
                runtime_id=runtime_id,
                avail_phys_bytes=avail_bytes,
                total_phys_bytes=total_bytes,
                total_vram_bytes=(nv_gpu or {}).get("totalVramBytes") if nv_gpu else None,
                free_vram_bytes=eff_free_vram if nv_gpu else None,
                context_length=rec_ctx if runtime_id == "llama-cuda" else 4096,
                model_name=repo_name,
                quant=quant,
                architecture=architecture,
                param_billions=param_billions,
            )
        else:
            compat = _classify_gguf_compatibility(quant)
            mem_fit = estimate_memory_fit(total_download_bytes, avail_bytes, total_bytes)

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
    return {"projectors": projectors, "bestProjector": best_projector, "variants": variants}

def inspect_hf_repo(
    repo_id: str,
    *,
    runtime_id: str = "geniex",
    env_report: dict[str, object] | None = None,
) -> dict[str, object]:
    """Inspect a Hugging Face GGUF repository and annotate quant recommendations."""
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
    live_free_vram = _probe_live_nvidia_free_vram() if runtime_id == "llama-cuda" else None
    mem = get_memory_info()
    analyzed = analyze_hf_siblings(
        siblings,
        avail_bytes=mem["availBytes"],
        total_bytes=mem["totalBytes"],
        runtime_id=runtime_id,
        env_report=env_report,
        repo_name=clean_repo,
        architecture=gguf_arch,
        param_billions=param_b,
        live_free_vram_bytes=live_free_vram,
    )
    if not analyzed["variants"]:
        raise ModelActionError(f"No .gguf files found in '{clean_repo}'.")

    if runtime_id == "llama-cuda":
        advisor_note = (
            "Estimates include weights + FP16 KV cache + CUDA runtime buffer (not file size alone). "
            "Q4_K_M is usually the best balance; partial GPU offload spills excess layers to system RAM and runs slower."
        )
    elif runtime_id == "llama-cpu":
        advisor_note = (
            "Estimates include weights + KV cache + CPU runtime buffer against current free system RAM. "
            "Q4_K_M or Q4_0 in compact 1B-8B models gives the best CPU responsiveness."
        )
    else:
        advisor_note = (
            "Compatibility and conservative RAM fit are shown separately below. "
            "Q4_0 is recommended as the starting point for Hexagon NPU."
        )

    return {
        "repo": clean_repo,
        "runtime": runtime_id,
        "gated": bool(data.get("gated", False)),
        "isVlm": len(analyzed["projectors"]) > 0,
        "projectors": analyzed["projectors"],
        "bestProjector": analyzed["bestProjector"],
        "variants": analyzed["variants"],
        "memory": mem,
        "runtimeAdvisorNote": advisor_note,
    }
