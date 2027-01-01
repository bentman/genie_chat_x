"""Drafters: small helper models that guess ahead so one particular model answers faster.

Ported from JARVISv7 (`models/drafters.py`, `services/model_hub.py`).
"""

from __future__ import annotations

import re
import shutil
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

from app.api.model_catalog import _hf_get_json
from app.api.model_support import ModelActionError

BUILT_IN = "built-in"
AUTO = "auto"
NGRAM = "ngram-simple"  # guesses by repeating text already in the chat; needs no download
OFF = "off"

_MIB = 1024**2
# Fastest first: (label, file name, llama spec-type, tokens guessed at once, GPU memory beside the file).
_METHODS = (
    ("LiLiCorr", re.compile(r"lilicorr", re.IGNORECASE), "draft-lilicorr", 7, 1024 * _MIB),
    ("DFlash2", re.compile(r"dflash2", re.IGNORECASE), "draft-dflash2", 7, 1024 * _MIB),
    # Measured: MiniCPM5 2B with its DSpark drafter on a 4 GB card, 20K context.
    ("DSpark", re.compile(r"dspark", re.IGNORECASE), "draft-dspark", 7, 512 * _MIB),
    ("DFlash", re.compile(r"dflash", re.IGNORECASE), "draft-dflash", 15, 1024 * _MIB),
    ("MTP", re.compile(r"(?:^|[-_.])mtp(?=[-_.]|$)", re.IGNORECASE), "draft-mtp", 2, 256 * _MIB),
)
_SOURCES = ("model", "reviewed", BUILT_IN, "declared", "base")
_AUTOMATIC = frozenset({"model", BUILT_IN})
# Drafters checked against their publisher's instructions: model -> (repository, file, bytes, tokens).
_REVIEWED = {
    "qwen/qwen3-4b-gguf": ("oneiron-dev/Qwen3-4B-DFlash2-GGUF", "qwen3-4b-dflash2-v2-swa-Q4_0-mix-d2t98k-Q4_0.gguf", 552_000_000, 11),
    "qwen/qwen3-8b-gguf": ("oneiron-dev/Qwen3-8B-DFlash2-GGUF", "qwen3-8b-dflash2-Q4_K_M.gguf", 693_000_000, 15),
    "unsloth/qwen3.5-4b-gguf": ("magnitudedev/Qwen3.5-4B-DFlash-GGUF", "Qwen3.5-4B-DFlash-Q8_0.gguf", 685_000_000, 15),
    "unsloth/qwen3.5-9b-gguf": ("oneiron-dev/Qwen3.5-9B-DFlash-GGUF", "qwen3.5-9b-zlab-dflash-Q4_0-raw-d2t98k-Q4_0.gguf", 965_000_000, 7),
}
_REPO_RE = re.compile(r"^[\w.-]+/[\w.-]+$")
_FILE_RE = re.compile(r"^(?:[\w.+-]+/)*[\w.+-]+\.gguf$", re.IGNORECASE)
_SEARCH_CACHE_SECONDS = 600.0
_SEARCH_CACHE_MAX = 64
_SEARCH_CACHE_LOCK = threading.Lock()
_SEARCH_CACHE: dict[str, tuple[float, list[tuple[str, str, int, str]]]] = {}


def parse_id(drafter_id: str) -> tuple[str, str]:
    """(repository, file) of a drafter id; refuses anything that could leave the model cache."""
    parts = str(drafter_id or "").split("/", 2)
    repo, file = "/".join(parts[:2]), parts[2] if len(parts) == 3 else ""
    if ".." in drafter_id or not _REPO_RE.match(repo) or not _FILE_RE.match(file):
        raise ModelActionError("That is not a drafter file.")
    return repo, file


def method_of(file: str) -> tuple[str, str, int, int] | None:
    """(label, spec-type, tokens, working bytes) from a drafter's file name."""
    stem = Path(file).stem
    for label, pattern, option, tokens, working in _METHODS:
        if pattern.search(stem):
            return label, option, tokens, working
    return None


def _repo_dir(cache_dir: Path, repo: str) -> Path:
    return cache_dir / f"models--{repo.replace('/', '--')}"


def installed_path(cache_dir: Path, repo: str, file: str) -> Path | None:
    for path in sorted(_repo_dir(cache_dir, repo).glob("snapshots/*")):
        if (path / file).is_file():
            return path / file
    return None


def make(cache_dir: Path, repo: str, file: str, size: int, source: str) -> dict[str, Any] | None:
    method = method_of(file)
    if method is None:
        return None
    label, option, tokens, working = method
    path = installed_path(cache_dir, repo, file)
    size = path.stat().st_size if path else int(size or 0)
    return {
        "id": f"{repo}/{file}", "repo": repo, "file": file, "method": label, "specType": option,
        "draftMax": tokens, "sizeBytes": size, "memoryBytes": size + working, "source": source,
        "path": str(path) if path else None, "installed": path is not None,
        "automatic": source in _AUTOMATIC,
    }


def _stem(repo: str) -> str:
    return re.sub(r"-gguf$", "", repo.rsplit("/", 1)[-1], flags=re.IGNORECASE).casefold()


def ranked(drafters: list[dict[str, Any] | None]) -> list[dict[str, Any]]:
    """One drafter of each method from each repository, in the order they should be tried."""
    labels = [m[0] for m in _METHODS]
    ordered = sorted(
        (d for d in drafters if d),
        key=lambda d: (_SOURCES.index(d["source"]), labels.index(d["method"]), not d["installed"], d["sizeBytes"]),
    )
    kept: dict[tuple[str, str], dict[str, Any]] = {}
    for drafter in ordered:
        kept.setdefault((drafter["repo"].casefold(), drafter["method"]), drafter)
    return list(kept.values())


def downloaded(cache_dir: Path) -> list[dict[str, Any]]:
    """Every drafter file in the model cache."""
    from app.runtimes.llamacpp_store import is_drafter_file

    found: dict[str, dict[str, Any]] = {}
    for repo_dir in sorted(cache_dir.glob("models--*")):
        repo = repo_dir.name[len("models--"):].replace("--", "/", 1)
        for snapshot in sorted(repo_dir.glob("snapshots/*")):
            for path in sorted(snapshot.rglob("*.gguf")):
                if "mmproj" in path.name.lower() or not path.is_file() or not is_drafter_file(path):
                    continue
                file = path.relative_to(snapshot).as_posix()
                item = make(cache_dir, repo, file, 0, "base")
                if item:
                    found[item["id"]] = item
    return list(found.values())


def known(entry: dict[str, Any], cache_dir: Path) -> list[dict[str, Any]]:
    """The drafters for a model that this computer knows of without asking Hugging Face, best first."""
    name = str(entry.get("name") or "").split(":")[0]
    found: list[dict[str, Any] | None] = []
    for item in downloaded(cache_dir):
        if item["repo"].casefold() == name.casefold():
            found.append(make(cache_dir, item["repo"], item["file"], 0, "model"))
    # Only the exact reviewed model repositories qualify, never an arbitrary same-named fork.
    if name.casefold() in _REVIEWED:
        repo, file, size, tokens = _REVIEWED[name.casefold()]
        item = make(cache_dir, repo, file, size, "reviewed")
        if item:
            found.append({**item, "draftMax": tokens})
    if (entry.get("ggufMeta") or {}).get("draftLayers"):
        found.append({
            "id": BUILT_IN, "repo": "", "file": "", "method": "MTP", "specType": "draft-mtp", "draftMax": 2,
            "sizeBytes": 0, "memoryBytes": 256 * _MIB, "source": BUILT_IN, "path": None,
            "installed": True, "automatic": True,
        })
    return ranked(found)


def no_download() -> dict[str, Any]:
    """Drafting without a drafter: good for editing or repeating text, little gain elsewhere."""
    return {
        "id": NGRAM, "repo": "", "file": "", "method": "Repeat", "specType": NGRAM, "draftMax": 8,
        "sizeBytes": 0, "memoryBytes": 0, "source": BUILT_IN, "path": None, "installed": True, "automatic": False,
    }


def selected(entry: dict[str, Any], cache_dir: Path, choice: str | None) -> tuple[dict[str, Any] | None, str | None]:
    """The drafter to serve with: the chosen one, else the best automatic one downloaded. With a note."""
    if choice == OFF:
        return None, None
    if choice == NGRAM:
        return no_download(), None
    found = known(entry, cache_dir)
    if choice in (None, "", AUTO):
        return next((d for d in found if d["installed"] and d["automatic"]), None), None
    drafter = next((d for d in found if d["id"] == choice), None)
    if drafter is None and choice != BUILT_IN:
        repo, file = parse_id(choice)
        drafter = make(cache_dir, repo, file, 0, "declared")
    if drafter and drafter["installed"]:
        return drafter, None
    return None, "The chosen drafter is not downloaded, so replies run without it."


def _gguf_sizes(repo: str) -> tuple[dict[str, int], dict[str, Any]]:
    info = _hf_get_json(f"https://huggingface.co/api/models/{urllib.parse.quote(repo)}?blobs=true")
    info = info if isinstance(info, dict) else {}
    sizes = {
        str(s.get("rfilename")): int(s.get("size") or 0)
        for s in info.get("siblings") or []
        if isinstance(s, dict) and str(s.get("rfilename") or "").lower().endswith(".gguf")
    }
    return sizes, info


def _canonical_repo_id(target: str) -> str:
    """Resolve canonical Hugging Face repo casing (base_model:drafter filters are case-sensitive)."""
    try:
        meta = _hf_get_json(f"https://huggingface.co/api/models/{urllib.parse.quote(target)}")
    except ModelActionError:
        return target
    return str(meta.get("id") or target) if isinstance(meta, dict) else target


def _published_for(repo: str, info: dict[str, Any]) -> list[tuple[str, str, int, str]]:
    """Fetch (repo, file, size, source) tuples published with `repo` or declaring it as base_model:drafter."""
    items: list[tuple[str, str, int, str]] = []
    siblings = info.get("siblings") or []
    for s in siblings:
        if not isinstance(s, dict):
            continue
        file = str(s.get("rfilename") or "")
        if not file.lower().endswith(".gguf") or not _is_drafter_name(file):
            continue
        lfs = s.get("lfs") if isinstance(s.get("lfs"), dict) else {}
        items.append((repo, file, int(s.get("size") or lfs.get("size") or 0), "model"))

    card = info.get("cardData") or {}
    base = card.get("base_model")
    if isinstance(base, list):
        if len(base) != 1:
            return items
        base = base[0]
    if card.get("base_model_relation") not in (None, "quantized"):
        return items
    # Without a declared parent, only a drafter targeting this repository itself qualifies.
    raw_target = str(base or repo)
    if not _REPO_RE.fullmatch(raw_target) or _stem(repo) not in {_stem(raw_target), raw_target.replace("/", "_").casefold()}:
        return items
    target = _canonical_repo_id(raw_target) if base else repo
    query = urllib.parse.urlencode(
        [("filter", f"base_model:drafter:{target}"), ("filter", "gguf"), ("sort", "downloads"),
         ("expand[]", "tags"), ("limit", "6")]
    )
    try:
        declared = _hf_get_json(f"https://huggingface.co/api/models?{query}")
    except ModelActionError:
        return items
    for item in declared if isinstance(declared, list) else []:
        other = str(item.get("id") or "")
        tags = item.get("tags") or []
        if not _REPO_RE.match(other) or "superseded" in tags or f"base_model:drafter:{target}" not in tags:
            continue
        try:
            files, _ = _gguf_sizes(other)
        except ModelActionError:
            continue
        items.extend((other, f, n, "declared") for f, n in files.items() if _is_drafter_name(f))
    return items


def search(
    entry: dict[str, Any],
    cache_dir: Path,
    *,
    repo_info: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Ask Hugging Face for drafters as well. Only repository names are sent."""
    repo = str(entry.get("name") or "").split(":")[0]
    found: list[dict[str, Any] | None] = list(known(entry, cache_dir))
    if entry.get("source") != "hf_cache" or not _REPO_RE.match(repo):
        return ranked(found)
    cache_key = repo.casefold()
    now = time.monotonic()
    with _SEARCH_CACHE_LOCK:
        cached_entry = _SEARCH_CACHE.get(cache_key)
    if cached_entry and now - cached_entry[0] <= _SEARCH_CACHE_SECONDS:
        remote_items = cached_entry[1]
    else:
        if repo_info is not None:
            info = repo_info
        else:
            _, info = _gguf_sizes(repo)
        remote_items = _published_for(repo, info)
        with _SEARCH_CACHE_LOCK:
            if len(_SEARCH_CACHE) >= _SEARCH_CACHE_MAX and cache_key not in _SEARCH_CACHE:
                oldest = min(_SEARCH_CACHE, key=lambda key: _SEARCH_CACHE[key][0])
                _SEARCH_CACHE.pop(oldest, None)
            _SEARCH_CACHE[cache_key] = (time.monotonic(), remote_items)
    found += [make(cache_dir, r, f, n, src) for r, f, n, src in remote_items]
    # What is on this computer keeps its place; the same file found again is not listed twice.
    unique: dict[str, dict[str, Any]] = {}
    for drafter in sorted((d for d in found if d), key=lambda d: _SOURCES.index(d["source"])):
        unique.setdefault(drafter["id"], drafter)
    return ranked(list(unique.values()))


def _is_drafter_name(file: str) -> bool:
    from app.api.model_catalog import is_draft_gguf

    return "mmproj" not in file.lower() and is_draft_gguf(file)


def remove(cache_dir: Path, drafter_id: str) -> None:
    """Delete one downloaded drafter; its folder goes too when nothing else is in it."""
    from app.runtimes.llamacpp_store import is_drafter_file

    repo, file = parse_id(drafter_id)
    path = installed_path(cache_dir, repo, file)
    repo_dir = _repo_dir(cache_dir, repo)
    if path is None or not is_drafter_file(path):
        raise ModelActionError("That drafter is not downloaded.")
    others = [p for p in repo_dir.glob("snapshots/*/**/*.gguf") if p.is_file() and p.relative_to(repo_dir).parts[2:] != Path(file).parts]
    try:
        if not others:
            shutil.rmtree(repo_dir)
            return
        for snapshot in repo_dir.glob("snapshots/*"):
            target = snapshot / file
            if target.is_symlink():
                blob = target.resolve()
                if blob.is_relative_to((repo_dir / "blobs").resolve()):
                    blob.unlink(missing_ok=True)
            target.unlink(missing_ok=True)
    except OSError as exc:
        raise ModelActionError(f"Could not delete the drafter; stop the model and try again: {exc}") from exc
