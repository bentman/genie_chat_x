"""Model catalog, Hugging Face quant advisor, localfs import, pull jobs, and safe deletion."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from app.api.geniex import find_geniex_binary, get_disk_info, get_memory_info

_HF_API_BASE = "https://huggingface.co/api"
_USER_AGENT = "GenieChatX/1.0"
_SPLIT_RE = re.compile(r"-\d{5}-of-\d{5}\.gguf$", re.IGNORECASE)
_QUANT_RE = re.compile(
    r"(?:^|[-_.])((?:UD-)?(?:IQ[1-4]_(?:XXS|XS|S|M|NL)|Q[2-8]_(?:K(?:_(?:S|M|L|XL))?|[01])|BF16|F16|F32))(?:[-_.]|$)",
    re.IGNORECASE,
)
_PARAM_B_RE = re.compile(r"(\d+(?:\.\d+)?)\s*B\b", re.IGNORECASE)
_PCT_RE = re.compile(r"(\d{1,3})%")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class ModelActionError(RuntimeError):
    """Raised when model listing, inspection, pull, or deletion validation fails."""


def _hf_headers() -> dict[str, str]:
    headers = {"Accept": "application/json", "User-Agent": _USER_AGENT}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        token_file = Path.home() / ".cache" / "huggingface" / "token"
        if token_file.is_file():
            try:
                token = token_file.read_text(encoding="utf-8").strip()
            except OSError:
                token = None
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


def parse_geniex_list_json(raw_json: str) -> list[dict[str, object]]:
    """Parse `geniex list --format json` output."""
    try:
        items = json.loads(raw_json or "[]")
    except json.JSONDecodeError as exc:
        raise ModelActionError(f"Invalid JSON from geniex list: {exc}") from exc
    if not isinstance(items, list):
        return []

    parsed: list[dict[str, object]] = []
    for item in items:
        if not isinstance(item, dict) or not item.get("name"):
            continue
        precisions = [str(p) for p in (item.get("precisions") or []) if p]
        parsed.append(
            {
                "name": str(item["name"]),
                "sizeBytes": int(item.get("size") or 0),
                "runtime": str(item.get("runtime") or "unknown"),
                "type": str(item.get("type") or "llm"),
                "precisions": precisions,
            }
        )
    return parsed


def list_installed_models(binary: str | None = None) -> list[dict[str, object]]:
    """Query installed models strictly via `geniex list --format json`."""
    exe = binary or find_geniex_binary()
    if not exe:
        raise ModelActionError("geniex.exe not found.")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            [exe, "list", "--format", "json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
            creationflags=flags,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ModelActionError(f"Failed to run geniex list: {exc}") from exc

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise ModelActionError(f"geniex list failed: {detail or proc.returncode}")
    return parse_geniex_list_json(proc.stdout)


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


def _estimate_kv_cache_bytes(param_b: float, context_length: int) -> int:
    # Conservative FP16 KV-cache footprint heuristic (~100-180 MiB per 1k ctx for 7B-8B GQA, scaled smoothly).
    mb_per_1k = max(24.0, min(640.0, param_b * 18.0))
    return int(mb_per_1k * (max(1024, context_length) / 1024.0) * 1024 * 1024)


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

    param_b = _infer_param_billions(model_name, estimated_model_bytes, quant)
    kv_bytes = _estimate_kv_cache_bytes(param_b, context_length)
    runtime_overhead = (650 if runtime_id == "llama-cuda" else 512) * 1024 * 1024
    estimated_need = int(estimated_model_bytes * 1.08) + kv_bytes + runtime_overhead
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

    if estimated_need <= int(vram_budget * 0.90):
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
            "recommendedContext": min(context_length, 4096),
            "recommendedGpuLayers": 99,
            "availBytes": avail_phys_bytes,
            "availVramBytes": usable_vram,
        }

    # Partial GPU offload: spill remainder to available system RAM only if system RAM can hold it.
    spill_bytes = max(0, estimated_need - vram_budget)
    total_layers = layer_count or (32 if param_b <= 9 else (40 if param_b <= 15 else (64 if param_b <= 35 else 80)))
    vram_for_weights = max(0, vram_budget - kv_bytes - runtime_overhead)
    gpu_fraction = max(0.0, min(0.95, vram_for_weights / max(1, estimated_model_bytes)))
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
            mem_fit = estimate_llama_fit(
                total_download_bytes,
                runtime_id=runtime_id,
                avail_phys_bytes=avail_bytes,
                total_phys_bytes=total_bytes,
                total_vram_bytes=(nv_gpu or {}).get("totalVramBytes") if nv_gpu else None,
                free_vram_bytes=(nv_gpu or {}).get("freeVramBytes") if nv_gpu else None,
                context_length=rec_ctx if runtime_id == "llama-cuda" else 4096,
                model_name=repo_name,
                quant=quant,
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
    mem = get_memory_info()
    analyzed = analyze_hf_siblings(
        siblings,
        avail_bytes=mem["availBytes"],
        total_bytes=mem["totalBytes"],
        runtime_id=runtime_id,
        env_report=env_report,
        repo_name=clean_repo,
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


def _path_size_bytes(target: Path) -> int:
    if target.is_file():
        return target.stat().st_size
    total = 0
    for item in target.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total


def remove_model_variant(
    target: str,
    *,
    allow_whole_model: bool = False,
    binary: str | None = None,
) -> dict[str, object]:
    """Remove an explicit `<model>:<precision>` variant (or whole model only when explicitly allowed)."""
    clean = (target or "").strip()
    if not clean:
        raise ModelActionError("Model target cannot be empty.")

    if not allow_whole_model:
        if ":" not in clean:
            raise ModelActionError(
                "Deletion requires an explicit '<model>:<precision>' identifier to avoid removing other variants."
            )
        name_part, prec_part = clean.rsplit(":", 1)
        if not name_part.strip() or not prec_part.strip():
            raise ModelActionError("Invalid '<model>:<precision>' target.")

    exe = binary or find_geniex_binary()
    if not exe:
        raise ModelActionError("geniex.exe not found.")

    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        proc = subprocess.run(
            [exe, "remove", clean, "-y"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            creationflags=flags,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ModelActionError(f"Failed to run geniex remove: {exc}") from exc

    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise ModelActionError(f"Failed to remove '{clean}': {detail or proc.returncode}")

    return {"removed": clean, "installed": list_installed_models(exe)}


class PullJobManager:
    """Runs `geniex pull` in background jobs and tracks download progress + verification."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, object]] = {}

    def get_job(self, job_id: str) -> dict[str, object] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def _update(self, job_id: str, **fields: object) -> None:
        with self._lock:
            if job_id in self._jobs:
                self._jobs[job_id].update(fields)

    def start_pull(
        self,
        *,
        model: str,
        precision: str | None = None,
        model_hub: str = "hf",
        local_path: str | None = None,
        model_type: str | None = None,
    ) -> dict[str, object]:
        exe = find_geniex_binary()
        if not exe:
            raise ModelActionError("geniex.exe not found.")

        hub = (model_hub or "hf").strip().lower()
        clean_model = (model or "").strip()
        clean_prec = (precision or "").strip()

        if hub not in {"aihub", "hf", "localfs"}:
            raise ModelActionError("Supported hubs: aihub, hf, localfs.")
        if not clean_model:
            raise ModelActionError("Model name is required.")

        if hub == "hf":
            if not clean_prec:
                raise ModelActionError(
                    "Hugging Face downloads require an explicit quant/precision selection."
                )
            target = f"{clean_model}:{clean_prec}"
            cmd = [exe, "pull", target, "--model-hub", "hf"]
        elif hub == "aihub":
            target = f"{clean_model}:{clean_prec}" if clean_prec else clean_model
            cmd = [exe, "pull", target, "--model-hub", "aihub"]
        else:
            raw_path = (local_path or "").strip()
            if not raw_path:
                raise ModelActionError("Local path is required for localfs import.")
            src_path = Path(raw_path)
            if not src_path.exists():
                raise ModelActionError(f"Local path does not exist: {raw_path}")
            if src_path.is_file() and src_path.suffix.lower() != ".zip":
                raise ModelActionError(
                    "GenieX localfs requires a model directory or an AI Hub .zip archive (place a standalone .gguf file inside a folder and select that folder)."
                )
            mtype = (model_type or "llm").strip().lower()
            if mtype not in {"llm", "vlm"}:
                raise ModelActionError("model_type must be 'llm' or 'vlm'.")

            needed = _path_size_bytes(src_path)
            free_bytes = get_disk_info()["freeBytes"]
            if needed > 0 and needed >= free_bytes:
                raise ModelActionError("Not enough free disk space to copy model into GenieX cache.")

            slug = clean_model if clean_model.startswith("local/") else f"local/{clean_model}"
            target = slug
            cmd = [
                exe,
                "pull",
                slug,
                "--model-hub",
                "localfs",
                "--local-path",
                str(src_path),
                "--model-type",
                mtype,
            ]

        job_id = uuid.uuid4().hex[:12]
        job = {
            "id": job_id,
            "target": target,
            "hub": hub,
            "expectedPrecision": clean_prec or None,
            "status": "running",
            "percent": 0,
            "message": f"Starting pull for {target}…",
            "error": None,
            "createdAt": time.time(),
        }
        with self._lock:
            self._jobs[job_id] = job

        thread = threading.Thread(
            target=self._run_job,
            args=(job_id, cmd, clean_model, clean_prec, hub),
            daemon=True,
        )
        thread.start()
        return dict(job)

    def _run_job(
        self,
        job_id: str,
        cmd: list[str],
        model_name: str,
        expected_prec: str,
        hub: str,
    ) -> None:
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        lines: list[str] = []
        try:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                creationflags=flags,
            )
            assert proc.stdout is not None
            buf = b""
            while True:
                chunk = proc.stdout.read(256)
                if not chunk:
                    break
                buf += chunk
                parts = re.split(rb"[\r\n]+", buf)
                buf = parts[-1]
                for raw_line in parts[:-1]:
                    text = _ANSI_RE.sub("", raw_line.decode("utf-8", errors="replace")).strip()
                    if not text:
                        continue
                    lines.append(text)
                    lines = lines[-40:]
                    pct_match = _PCT_RE.search(text)
                    if pct_match:
                        self._update(
                            job_id,
                            percent=min(99, int(pct_match.group(1))),
                            message=text[:140],
                        )
                    elif "fetching" in text.lower() or "copy" in text.lower():
                        self._update(job_id, message=text[:140])

            code = proc.wait()
            if code != 0:
                tail = " ".join(lines[-5:])
                if any(tok in tail.lower() for tok in ("401", "403", "gated", "unauthorized", "forbidden")):
                    err = (
                        "Gated or private Hugging Face model: accept the license on Hugging Face and authenticate locally via `hf auth login` or HF_TOKEN."
                    )
                else:
                    err = tail or f"geniex pull exited with code {code}"
                self._update(job_id, status="failed", error=err, message=err)
                return

            installed = list_installed_models()
            expected_name = model_name if hub != "localfs" or model_name.startswith("local/") else f"local/{model_name}"
            matched = next((m for m in installed if m["name"] == expected_name), None)
            if not matched:
                self._update(
                    job_id,
                    status="failed",
                    error=f"Download exited cleanly but '{expected_name}' was not found in geniex list --format json.",
                )
                return
            if expected_prec and expected_prec not in matched["precisions"]:
                self._update(
                    job_id,
                    status="failed",
                    error=f"Requested precision '{expected_prec}' not found after pull (got {matched['precisions']}).",
                )
                return

            self._update(
                job_id,
                status="completed",
                percent=100,
                message=f"Ready: {matched['name']} ({', '.join(matched['precisions'])})",
            )
        except Exception as exc:
            self._update(job_id, status="failed", error=str(exc), message=str(exc))

    def start_hf_gguf_download(
        self,
        *,
        repo: str,
        precision: str,
        gguf_store: object,
        runtime_id: str = "llama-cuda",
        env_report: dict[str, object] | None = None,
        hf_resolve_base: str = "https://huggingface.co",
        variant_override: dict[str, object] | None = None,
        projector_override: dict[str, object] | None = None,
    ) -> dict[str, object]:
        """Download GGUF variant (including split shards + optional mmproj) into managed GGUF cache."""
        clean_repo = (repo or "").strip().strip("/")
        clean_prec = (precision or "").strip()
        if "/" not in clean_repo:
            raise ModelActionError("Repository must be in '<owner>/<repo>' format.")
        if not clean_prec:
            raise ModelActionError("Hugging Face downloads require an explicit quant/precision selection.")

        if variant_override is not None:
            variant = variant_override
            projector = projector_override
            is_vlm = projector is not None
        else:
            inspected = inspect_hf_repo(clean_repo, runtime_id=runtime_id, env_report=env_report)
            variant = next(
                (v for v in inspected["variants"] if str(v["precision"]).upper() == clean_prec.upper()),
                None,
            )
            if not variant:
                raise ModelActionError(f"Precision '{clean_prec}' not found in '{clean_repo}'.")
            clean_prec = str(variant["precision"])
            projector = inspected.get("bestProjector")
            is_vlm = bool(inspected.get("isVlm"))

        file_details = list(variant.get("fileDetails") or [])
        if not file_details:
            file_details = [{"file": f, "sizeBytes": 0, "oid": None} for f in (variant.get("files") or [])]
        if not file_details:
            raise ModelActionError(f"No downloadable GGUF files listed for '{clean_repo}:{clean_prec}'.")

        all_items: list[dict[str, object]] = [dict(item, isProjector=False) for item in file_details]
        if projector and projector.get("file"):
            all_items.append(
                {
                    "file": projector["file"],
                    "sizeBytes": int(projector.get("sizeBytes") or 0),
                    "oid": projector.get("oid"),
                    "isProjector": True,
                }
            )

        total_expected = sum(int(i.get("sizeBytes") or 0) for i in all_items)
        managed_dir = Path(getattr(gguf_store, "managed_dir"))
        managed_dir.mkdir(parents=True, exist_ok=True)
        free_bytes = get_disk_info(managed_dir)["freeBytes"]
        if total_expected > 0 and total_expected + (256 * 1024 * 1024) >= free_bytes:
            raise ModelActionError("Not enough free disk space in managed GGUF cache for this download.")

        target = f"{clean_repo}:{clean_prec}"
        job_id = uuid.uuid4().hex[:12]
        job = {
            "id": job_id,
            "target": target,
            "hub": "hf",
            "expectedPrecision": clean_prec,
            "status": "running",
            "percent": 0,
            "message": f"Starting GGUF download for {target}…",
            "error": None,
            "createdAt": time.time(),
        }
        with self._lock:
            self._jobs[job_id] = job

        thread = threading.Thread(
            target=self._run_hf_gguf_job,
            args=(job_id, clean_repo, clean_prec, all_items, gguf_store, is_vlm, hf_resolve_base),
            daemon=True,
        )
        thread.start()
        return dict(job)

    def _run_hf_gguf_job(
        self,
        job_id: str,
        repo: str,
        precision: str,
        items: list[dict[str, object]],
        gguf_store: object,
        is_vlm: bool,
        hf_resolve_base: str,
    ) -> None:
        safe_repo = re.sub(r"[^A-Za-z0-9._-]+", "__", repo)
        safe_prec = re.sub(r"[^A-Za-z0-9._-]+", "_", precision)
        managed_dir = Path(getattr(gguf_store, "managed_dir")).resolve()
        dest_dir = (managed_dir / safe_repo / safe_prec).resolve()
        if not dest_dir.is_relative_to(managed_dir):
            self._update(job_id, status="failed", error="Invalid target directory.", message="Invalid target directory.")
            return
        dest_dir.mkdir(parents=True, exist_ok=True)

        total_expected = sum(int(i.get("sizeBytes") or 0) for i in items)
        downloaded_total = 0
        part_files: list[Path] = []
        final_model_files: list[Path] = []
        mmproj_final: Path | None = None
        encoded_repo = urllib.parse.quote(repo, safe="/")

        try:
            for idx, item in enumerate(items, start=1):
                rel_file = str(item["file"])
                expected_size = int(item.get("sizeBytes") or 0)
                expected_oid = str(item.get("oid") or "").strip().lower() or None
                is_proj = bool(item.get("isProjector"))
                filename = Path(rel_file.replace("\\", "/")).name
                final_path = (dest_dir / filename).resolve()
                if not final_path.is_relative_to(dest_dir):
                    raise ModelActionError(f"Unsafe filename '{rel_file}'.")

                part_path = final_path.with_name(final_path.name + ".part")
                part_files.append(part_path)

                encoded_file = urllib.parse.quote(rel_file.replace("\\", "/"), safe="/")
                url = f"{hf_resolve_base.rstrip('/')}/{encoded_repo}/resolve/main/{encoded_file}"
                headers = _hf_headers()
                headers["Accept"] = "application/octet-stream"
                req = urllib.request.Request(url, headers=headers)

                try:
                    resp = urllib.request.urlopen(req, timeout=60)
                except urllib.error.HTTPError as exc:
                    if exc.code in (401, 403):
                        raise ModelActionError(
                            "Gated or private Hugging Face model: accept the license on Hugging Face and set HF_TOKEN or `hf auth login`."
                        ) from exc
                    raise ModelActionError(f"Download failed for {filename}: HTTP {exc.code}") from exc

                sha256 = hashlib.sha256() if expected_oid else None
                file_bytes = 0
                with resp, part_path.open("wb") as out_fh:
                    content_len = resp.headers.get("Content-Length")
                    item_total = int(content_len) if (content_len and content_len.isdigit()) else expected_size
                    if total_expected == 0 and item_total > 0:
                        total_expected = item_total
                    while True:
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        out_fh.write(chunk)
                        if sha256 is not None:
                            sha256.update(chunk)
                        file_bytes += len(chunk)
                        downloaded_total += len(chunk)
                        pct = min(99, int((downloaded_total / max(1, total_expected)) * 100)) if total_expected > 0 else 0
                        self._update(
                            job_id,
                            percent=pct,
                            message=(
                                f"Downloading {idx}/{len(items)}: {filename} "
                                f"({downloaded_total / (1024**3):.2f}"
                                + (f" / {total_expected / (1024**3):.2f} GiB)" if total_expected > 0 else " GiB)")
                            ),
                        )

                if expected_size > 0 and file_bytes != expected_size:
                    raise ModelActionError(
                        f"Downloaded size mismatch for {filename} (expected {expected_size} bytes, got {file_bytes})."
                    )
                if sha256 is not None and expected_oid:
                    actual_oid = sha256.hexdigest().lower()
                    if actual_oid != expected_oid:
                        raise ModelActionError(
                            f"SHA256 verification failed for {filename}."
                        )

                part_path.replace(final_path)
                part_files.remove(part_path)
                if is_proj:
                    mmproj_final = final_path
                else:
                    final_model_files.append(final_path)

            final_model_files.sort(key=lambda p: p.name.lower())
            gguf_store.register_managed(  # type: ignore[attr-defined]
                name=repo,
                precision=precision,
                files=final_model_files,
                mmproj_path=mmproj_final,
                model_type="vlm" if (is_vlm or mmproj_final is not None) else "llm",
            )
            self._update(
                job_id,
                status="completed",
                percent=100,
                message=f"Ready: {repo}:{precision}",
            )
        except Exception as exc:
            for p in part_files:
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
            err = str(exc)
            self._update(job_id, status="failed", error=err, message=err)
