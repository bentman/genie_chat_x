"""Model API helpers and compatibility exports for catalog and pull operations."""

from __future__ import annotations

import json
import subprocess

from app.api.geniex import find_geniex_binary, get_disk_info, get_memory_info
from app.api.model_jobs import PullJobManager
from app.api.model_catalog import (
    _SPLIT_RE,
    _detect_quant_tag,
    _hf_get_json,
    _hf_headers,
    analyze_hf_siblings,
    estimate_llama_fit,
    estimate_memory_fit,
    inspect_hf_repo,
    list_aihub_models,
    parse_aihub_table,
    recommend_hf_model,
    search_hf_gguf,
)
from app.api.model_support import ModelActionError, _ANSI_RE, _path_size_bytes, _resolve_hf_token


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
