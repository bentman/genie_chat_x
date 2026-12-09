"""Configurable external search providers: DDGS meta-search, Google (free), SearXNG, Tavily, and Wikipedia."""

from __future__ import annotations

import json
import os
import platform
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

_ARCH_TAG = "ARM64" if (platform.machine() or "").lower() in {"arm64", "aarch64"} else "Win64; x64"
_USER_AGENT = f"Mozilla/5.0 (Windows NT 10.0; {_ARCH_TAG}) GenieChatX/1.0"
_SPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")
_CMD_PREFIX_RE = re.compile(
    r"^(?:please\s+)?(?:can\s+you\s+|could\s+you\s+)?"
    r"(?:search(?:\s+the\s+web)?(?:\s+(?:for|about|to\s+(?:answer|find|check|explain)))?"
    r"|look\s+up|find(?:\s+me)?|google)\s+",
    re.IGNORECASE,
)
_STOPWORDS = {
    "a", "an", "and", "are", "about", "as", "at", "be", "by", "can", "could",
    "for", "from", "how", "i", "in", "is", "it", "me", "of", "on", "or",
    "please", "that", "the", "this", "to", "uses", "using", "what", "when",
    "where", "which", "who", "why", "with", "would", "you", "your",
}

PROVIDERS = ("auto", "google_free", "ddgs", "searxng", "tavily")
DEFAULT_SEARXNG_URL = "http://127.0.0.1:8080"
DEFAULT_TAVILY_URL = "https://api.tavily.com/search"


class SearchError(RuntimeError):
    """Raised when a search query or provider configuration fails."""


def _default_config_path() -> Path:
    local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(local_app) / "GenieChatX" / "search_config.json"


def _validate_http_url(raw_url: str, label: str) -> str:
    clean = (raw_url or "").strip().rstrip("/")
    parsed = urllib.parse.urlsplit(clean)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise SearchError(f"{label} must be a valid http:// or https:// URL.")
    return clean


class SearchConfigStore:
    """Thread-safe JSON persistence for external search provider configuration."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or _default_config_path()
        self._lock = threading.Lock()

    def _defaults(self) -> dict[str, object]:
        return {
            "defaultProvider": "auto",
            "maxResults": 5,
            "includeWikipedia": True,
            "searxngUrl": DEFAULT_SEARXNG_URL,
            "tavilyUrl": DEFAULT_TAVILY_URL,
            "tavilyApiKey": "",
        }

    def get_raw(self) -> dict[str, object]:
        cfg = self._defaults()
        with self._lock:
            if self.path.is_file():
                try:
                    loaded = json.loads(self.path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        for key in cfg:
                            if key in loaded and loaded[key] is not None:
                                cfg[key] = loaded[key]
                except (OSError, json.JSONDecodeError):
                    pass
        if cfg["defaultProvider"] not in PROVIDERS:
            cfg["defaultProvider"] = "auto"
        cfg["maxResults"] = max(1, min(10, int(cfg.get("maxResults") or 5)))
        cfg["includeWikipedia"] = bool(cfg.get("includeWikipedia", True))
        return cfg

    def get_public(self) -> dict[str, object]:
        raw = self.get_raw()
        env_key = bool(os.environ.get("TAVILY_API_KEY", "").strip())
        saved_key = str(raw.get("tavilyApiKey") or "").strip()
        return {
            "defaultProvider": raw["defaultProvider"],
            "maxResults": raw["maxResults"],
            "includeWikipedia": raw["includeWikipedia"],
            "searxngUrl": raw["searxngUrl"],
            "tavilyUrl": raw["tavilyUrl"],
            "hasTavilyApiKey": bool(saved_key) or env_key,
            "tavilyKeySource": "saved" if saved_key else ("env" if env_key else "none"),
            "providers": [
                {"id": "auto", "label": "Auto (ddgs meta → Google → Bing/Yahoo → Wikipedia)"},
                {"id": "google_free", "label": "Google (Free via ddgs)"},
                {"id": "ddgs", "label": "DDGS (Auto Meta-Search)"},
                {"id": "searxng", "label": "SearXNG (Local / Self-hosted)"},
                {"id": "tavily", "label": "Tavily (API or Local Endpoint)"},
            ],
        }

    def update(self, patch: dict[str, object]) -> dict[str, object]:
        current = self.get_raw()

        if "defaultProvider" in patch:
            prov = str(patch["defaultProvider"] or "").strip()
            if prov not in PROVIDERS:
                raise SearchError(f"Unsupported provider '{prov}'.")
            current["defaultProvider"] = prov

        if "maxResults" in patch:
            try:
                val = int(patch["maxResults"])  # type: ignore[arg-type]
            except (TypeError, ValueError) as exc:
                raise SearchError("maxResults must be an integer between 1 and 10.") from exc
            if not (1 <= val <= 10):
                raise SearchError("maxResults must be between 1 and 10.")
            current["maxResults"] = val

        if "includeWikipedia" in patch:
            current["includeWikipedia"] = bool(patch["includeWikipedia"])

        if "searxngUrl" in patch:
            current["searxngUrl"] = _validate_http_url(str(patch["searxngUrl"]), "SearXNG URL")

        if "tavilyUrl" in patch:
            current["tavilyUrl"] = _validate_http_url(str(patch["tavilyUrl"]), "Tavily URL")

        if "tavilyApiKey" in patch and patch["tavilyApiKey"] is not None:
            # Allow explicit empty string to clear saved key.
            current["tavilyApiKey"] = str(patch["tavilyApiKey"]).strip()

        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(current, indent=2), encoding="utf-8")
            tmp.replace(self.path)

        return self.get_public()


def distill_search_query(query: str) -> str:
    """Strip conversational command prefixes and filler words into crisp search keywords."""
    cleaned = _SPACE_RE.sub(" ", (query or "")).strip()
    cleaned = _CMD_PREFIX_RE.sub("", cleaned).strip()
    tokens = [t for t in re.findall(r"[A-Za-z0-9._+-]+", cleaned) if t.lower() not in _STOPWORDS]
    if len(tokens) >= 2:
        return " ".join(tokens)
    return cleaned or _SPACE_RE.sub(" ", (query or "")).strip()


def extract_keywords(query: str) -> list[str]:
    """Extract meaningful lowercase tokens from a query."""
    tokens = _WORD_RE.findall((query or "").lower())
    meaningful = [tok for tok in tokens if tok not in _STOPWORDS and len(tok) > 1]
    return meaningful if meaningful else tokens


def _normalize_item(title: str, url: str, snippet: str, source: str) -> dict[str, str] | None:
    clean_url = (url or "").strip()
    clean_title = _SPACE_RE.sub(" ", (title or "")).strip()[:160]
    clean_snip = _SPACE_RE.sub(" ", (snippet or "")).strip()
    if len(clean_snip) > 360:
        clean_snip = clean_snip[:359].rstrip() + "…"
    if not clean_title or not (clean_url.startswith("http://") or clean_url.startswith("https://")):
        return None
    return {
        "title": clean_title,
        "url": clean_url,
        "snippet": clean_snip,
        "source": source,
    }


def search_ddgs_backend(query: str, *, backend: str, limit: int = 5, timeout: float = 10.0) -> list[dict[str, str]]:
    """Query `ddgs` meta-search or a named backend (`auto`, `google`, `bing,yahoo`)."""
    try:
        from ddgs import DDGS
    except ImportError as exc:
        raise SearchError("ddgs is not installed in backend/.venv.") from exc

    fetch_limit = max(10, int(limit))
    try:
        rows = DDGS(timeout=int(timeout)).text(query, max_results=fetch_limit, backend=backend)
    except Exception as exc:
        raise SearchError(f"{backend} failed: {exc}") from exc

    results: list[dict[str, str]] = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        item = _normalize_item(
            str(row.get("title") or ""),
            str(row.get("href") or row.get("url") or ""),
            str(row.get("body") or row.get("snippet") or ""),
            backend,
        )
        if item:
            results.append(item)
            if len(results) >= limit:
                break
    return results


def search_wikipedia(query: str, *, limit: int = 2, timeout: float = 8.0) -> list[dict[str, str]]:
    """Query Wikipedia MediaWiki API as supplementary encyclopedia context."""
    keywords = extract_keywords(query)
    wiki_query = " ".join(keywords[:6]) if keywords else query
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "generator": "search",
            "gsrsearch": wiki_query,
            "gsrlimit": str(limit),
            "prop": "extracts|info",
            "exintro": "1",
            "explaintext": "1",
            "exchars": "450",
            "inprop": "url",
            "format": "json",
            "utf8": "1",
        }
    )
    req = urllib.request.Request(
        f"https://en.wikipedia.org/w/api.php?{params}",
        headers={"User-Agent": _USER_AGENT},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        payload = json.loads(resp.read().decode("utf-8"))

    pages = payload.get("query", {}).get("pages", {})
    if not isinstance(pages, dict):
        return []
    ordered = sorted(
        pages.values(),
        key=lambda p: p.get("index", 9999) if isinstance(p, dict) else 9999,
    )
    results: list[dict[str, str]] = []
    for page in ordered:
        if not isinstance(page, dict):
            continue
        page_id = page.get("pageid")
        full_url = str(
            page.get("fullurl")
            or (f"https://en.wikipedia.org/?curid={page_id}" if page_id else "")
        )
        item = _normalize_item(
            f"{page.get('title', '')} — Wikipedia",
            full_url,
            str(page.get("extract") or ""),
            "wikipedia",
        )
        if item:
            results.append(item)
        if len(results) >= limit:
            break
    return results


def search_searxng(query: str, *, base_url: str, limit: int = 5, timeout: float = 8.0) -> list[dict[str, str]]:
    """Query a local or self-hosted SearXNG JSON endpoint (`<base_url>/search?format=json`)."""
    clean_base = _validate_http_url(base_url, "SearXNG URL")
    params = urllib.parse.urlencode({"q": query, "format": "json"})
    req = urllib.request.Request(
        f"{clean_base}/search?{params}",
        headers={"Accept": "application/json", "User-Agent": _USER_AGENT},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise SearchError(f"SearXNG returned HTTP {exc.code} (ensure format=json is enabled).") from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        raise SearchError(f"Could not reach SearXNG at {clean_base}: {exc}") from exc

    results: list[dict[str, str]] = []
    for row in payload.get("results") or []:
        if not isinstance(row, dict):
            continue
        item = _normalize_item(
            str(row.get("title") or ""),
            str(row.get("url") or ""),
            str(row.get("content") or row.get("snippet") or ""),
            "searxng",
        )
        if item:
            results.append(item)
        if len(results) >= limit:
            break
    return results


def search_tavily(
    query: str,
    *,
    endpoint_url: str,
    api_key: str,
    limit: int = 5,
    timeout: float = 10.0,
) -> list[dict[str, str]]:
    """Query Tavily Search API or a custom/local Tavily-compatible endpoint."""
    clean_url = _validate_http_url(endpoint_url, "Tavily URL")
    effective_key = (api_key or "").strip() or os.environ.get("TAVILY_API_KEY", "").strip()
    if clean_url.startswith("https://api.tavily.com") and not effective_key:
        raise SearchError("Tavily API requires an API key (configure it in Search settings or TAVILY_API_KEY).")

    body_dict: dict[str, object] = {
        "query": query,
        "max_results": limit,
        "search_depth": "basic",
    }
    if effective_key:
        body_dict["api_key"] = effective_key

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": _USER_AGENT,
    }
    if effective_key:
        headers["Authorization"] = f"Bearer {effective_key}"

    req = urllib.request.Request(
        clean_url,
        data=json.dumps(body_dict).encode("utf-8"),
        method="POST",
        headers=headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise SearchError(f"Tavily returned HTTP {exc.code}.") from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
        raise SearchError(f"Tavily request failed: {exc}") from exc

    results: list[dict[str, str]] = []
    for row in payload.get("results") or []:
        if not isinstance(row, dict):
            continue
        item = _normalize_item(
            str(row.get("title") or ""),
            str(row.get("url") or ""),
            str(row.get("content") or row.get("snippet") or ""),
            "tavily",
        )
        if item:
            results.append(item)
        if len(results) >= limit:
            break
    return results


def format_search_context(query: str, results: list[dict[str, str]]) -> str:
    """Format search snippets into a numbered context block for the LLM."""
    if not results:
        return ""
    lines = [f"External search snippets for: {query}"]
    for idx, item in enumerate(results, start=1):
        lines.append(f"[{idx}] {item['title']} ({item['url']})")
        if item.get("snippet"):
            lines.append(item["snippet"])
        lines.append("")
    return "\n".join(lines).strip()


def run_search(
    query: str,
    *,
    config_store: SearchConfigStore,
    provider_override: str | None = None,
    distill: bool = True,
) -> dict[str, object]:
    """Execute external search using the selected or configured provider."""
    raw_query = _SPACE_RE.sub(" ", (query or "")).strip()
    if not raw_query:
        raise SearchError("Search query cannot be empty.")
    effective_query = (distill_search_query(raw_query) if distill else raw_query)[:300]

    cfg = config_store.get_raw()
    provider = (provider_override or str(cfg["defaultProvider"])).strip()
    if provider not in PROVIDERS:
        raise SearchError(f"Unsupported search provider '{provider}'.")

    limit = int(cfg["maxResults"])
    include_wiki = bool(cfg["includeWikipedia"])
    warnings: list[str] = []
    primary: list[dict[str, str]] = []
    used_provider = provider

    if provider == "auto":
        for candidate, fn in (
            ("ddgs_auto", lambda: search_ddgs_backend(effective_query, backend="auto", limit=limit)),
            ("google_free", lambda: search_ddgs_backend(effective_query, backend="google", limit=limit)),
            ("bing_yahoo", lambda: search_ddgs_backend(effective_query, backend="bing,yahoo", limit=limit)),
        ):
            try:
                hits = fn()
                if hits:
                    primary = hits
                    used_provider = candidate
                    break
            except Exception as exc:
                warnings.append(f"{candidate}: {exc}")
        if not primary and not include_wiki:
            raise SearchError(f"Auto search returned no results ({'; '.join(warnings) or 'no matches'}).")
    elif provider == "google_free":
        primary = search_ddgs_backend(effective_query, backend="google", limit=limit)
    elif provider == "ddgs":
        primary = search_ddgs_backend(effective_query, backend="auto", limit=limit)
    elif provider == "searxng":
        primary = search_searxng(effective_query, base_url=str(cfg["searxngUrl"]), limit=limit)
    elif provider == "tavily":
        primary = search_tavily(
            effective_query,
            endpoint_url=str(cfg["tavilyUrl"]),
            api_key=str(cfg.get("tavilyApiKey") or ""),
            limit=limit,
        )

    wiki: list[dict[str, str]] = []
    if include_wiki and provider in ("auto", "google_free", "ddgs"):
        try:
            wiki = search_wikipedia(effective_query, limit=2)
        except Exception as exc:
            warnings.append(f"wikipedia: {exc}")

    seen: set[str] = set()
    merged: list[dict[str, str]] = []
    for item in [*primary, *wiki]:
        if item["url"] in seen:
            continue
        seen.add(item["url"])
        merged.append(item)

    if not merged:
        detail = f" ({'; '.join(warnings)})" if warnings else ""
        raise SearchError(f"No search results found via {provider}{detail}.")

    return {
        "query": effective_query,
        "provider": used_provider,
        "results": merged,
        "contextText": format_search_context(effective_query, merged),
        "warnings": warnings,
        "snippetBased": True,
    }
