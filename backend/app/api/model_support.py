"""Shared model action errors and local model-path helpers."""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


class ModelActionError(RuntimeError):
    """Raised when model listing, inspection, pull, or deletion validation fails."""


def _resolve_hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        token_file = Path.home() / ".cache" / "huggingface" / "token"
        if token_file.is_file():
            try:
                token = token_file.read_text(encoding="utf-8").strip()
            except OSError:
                token = None
    return token or None


def _path_size_bytes(target: Path) -> int:
    if target.is_file():
        return target.stat().st_size
    total = 0
    for item in target.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total


def _hf_repo_disk_bytes(repo_dir: Path) -> int:
    blobs = repo_dir / "blobs"
    target = blobs if blobs.is_dir() else repo_dir
    if not target.is_dir():
        return 0
    total = 0
    for p in target.rglob("*"):
        try:
            if p.is_file() and not p.is_symlink():
                total += p.stat().st_size
        except OSError:
            pass
    return total
