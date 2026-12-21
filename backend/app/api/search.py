"""Configurable external search providers: DDGS meta-search, Google (free), SearXNG, Tavily, and Wikipedia."""

from __future__ import annotations

import json
import os
import platform
import re
import base64
import binascii
import ctypes
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

_ARCH_TAG = "ARM64" if (platform.machine() or "").lower() in {"arm64", "aarch64"} else "Win64; x64"
_USER_AGENT = f"Mozilla/5.0 (Windows NT 10.0; {_ARCH_TAG}) GenieChatX/1.0"
_SPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")
_SENSITIVE_QUERY_PATTERNS = (
    re.compile(
        r"(?i)\b(?:api[\s_-]?key|access[\s_-]?token|auth(?:orization)?|bearer|"
        r"password|passwd|passphrase|secret|client[\s_-]?secret|private[\s_-]?key)"
        r"\b\s*(?::|=|\bis\b)\s*(?:\"[^\"]*\"|'[^']*'|bearer\s+[A-Za-z0-9._~+/-]+=*|[^\s,;]+)"
    ),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*"),
    re.compile(
        r"(?i)\b(?:sk-[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|"
        r"github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{20,}|"
        r"tvly-[A-Za-z0-9_-]{12,}|AIza[0-9A-Za-z_-]{30,}|"
        r"xox[baprs]-[A-Za-z0-9-]{10,}|AKIA[0-9A-Z]{16}|"
        r"npm_[A-Za-z0-9]{36}|pypi-[A-Za-z0-9_-]{50,})\b"
    ),
    re.compile(r"(?i)\b(?:https?://)?[^/\s:@]+:[^/\s@]+@"),
    re.compile(r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"),
    re.compile(
        r"(?<!\w)(?:\+\d{1,3}[ .-]?)?"
        r"(?:\(\d{3}\)[ .-]?\d{3}[ .-]?\d{4}|\d{3}[ .-]\d{3}[ .-]\d{4}|"
        r"\d{3}[ .-]\d{4})"
        r"(?!\w)|(?<!\d)\+?\d{10,15}(?!\d)"
    ),
    re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"),
    re.compile(r"(?i)(?<![0-9a-f:])(?:[0-9a-f]{0,4}:){2,7}[0-9a-f]{0,4}(?![0-9a-f:])"),
    re.compile(
        r"(?i)(?:[A-Z]:\\(?:Users\\[^\\\s]+\\[^\s,;\"']*|[^\s,;\"']+)"
        r"|\\\\[^\\\s]+\\[^\\\s]+(?:\\[^\s,;\"']*)?)"
    ),
)
_CMD_PREFIX_RE = re.compile(
    r"^(?:please\s+)?(?:can\s+you\s+|could\s+you\s+)?"
    r"(?:search(?:\s+the\s+web)?(?:\s+(?:for|about|to\s+(?:answer|find|check|explain)))?"
    r"|look\s+up|find(?:\s+me)?|google)\s+",
    re.IGNORECASE,
)
_STOPWORDS = {
    "a", "an", "and", "are", "about", "as", "at", "be", "by", "can", "could",
    "for", "from", "how", "i", "in", "is", "it", "me", "of", "on", "or",
    "filtered", "please", "that", "the", "this", "to", "uses", "using", "what", "when",
    "where", "which", "who", "why", "with", "would", "you", "your",
}

PROVIDERS = ("duckduckgo", "ddgs", "auto", "google_free", "searxng", "tavily")
DEFAULT_SEARXNG_URL = "http://127.0.0.1:8080"
DEFAULT_TAVILY_URL = "https://api.tavily.com/search"
_SECRET_PREFIX = "dpapi:"
_FILTERED_MARKER = "[filtered]"
_DUCKDUCKGO_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def sanitize_search_query(query: str) -> str:
    """Redact common secrets and identifiers before a query leaves the device."""
    sanitized = query or ""
    for pattern in _SENSITIVE_QUERY_PATTERNS:
        sanitized = pattern.sub(_FILTERED_MARKER, sanitized)
    sanitized = _SPACE_RE.sub(" ", sanitized).strip()
    useful_text = sanitized.replace(_FILTERED_MARKER, "").strip(" ,;:-")
    if not re.search(r"[A-Za-z0-9]{2,}", useful_text):
        raise SearchError("Search query was empty or contained only filtered private information.")
    return sanitized


class _DataBlob(ctypes.Structure):
    _fields_ = [
        ("cbData", ctypes.c_ulong),
        ("pbData", ctypes.POINTER(ctypes.c_ubyte)),
    ]


def _protect_secret(raw: str) -> str:
    if not raw:
        return ""
    if sys.platform != "win32":
        return "base64:" + base64.b64encode(raw.encode("utf-8")).decode("ascii")

    plain = raw.encode("utf-8")
    source = ctypes.create_string_buffer(plain)
    in_blob = _DataBlob(len(plain), ctypes.cast(source, ctypes.POINTER(ctypes.c_ubyte)))
    out_blob = _DataBlob()
    crypt32 = ctypes.windll.crypt32
    crypt32.CryptProtectData.argtypes = [
        ctypes.POINTER(_DataBlob),
        ctypes.c_wchar_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.POINTER(_DataBlob),
    ]
    crypt32.CryptProtectData.restype = ctypes.c_int
    if not crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        "GenieChatX Tavily API key",
        None,
        None,
        None,
        0,
        ctypes.byref(out_blob),
    ):
        raise SearchError("Windows could not protect the Tavily API key.")
    try:
        protected = ctypes.string_at(out_blob.pbData, out_blob.cbData)
        return _SECRET_PREFIX + base64.b64encode(protected).decode("ascii")
    finally:
        if out_blob.pbData:
            ctypes.windll.kernel32.LocalFree(out_blob.pbData)


def _unprotect_secret(stored: str) -> str:
    if not stored:
        return ""
    if stored.startswith("base64:") and sys.platform != "win32":
        try:
            return base64.b64decode(stored[len("base64:"):]).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            return ""
    if not stored.startswith(_SECRET_PREFIX):
        return stored
    if sys.platform != "win32":
        return ""
    try:
        protected = base64.b64decode(stored[len(_SECRET_PREFIX):])
    except (ValueError, binascii.Error):
        return ""
    source = ctypes.create_string_buffer(protected)
    in_blob = _DataBlob(len(protected), ctypes.cast(source, ctypes.POINTER(ctypes.c_ubyte)))
    out_blob = _DataBlob()
    crypt32 = ctypes.windll.crypt32
    crypt32.CryptUnprotectData.argtypes = [
        ctypes.POINTER(_DataBlob),
        ctypes.POINTER(ctypes.c_wchar_p),
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.POINTER(_DataBlob),
    ]
    crypt32.CryptUnprotectData.restype = ctypes.c_int
    if not crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        None,
        None,
        None,
        0,
        ctypes.byref(out_blob),
    ):
        return ""
    try:
        return ctypes.string_at(out_blob.pbData, out_blob.cbData).decode("utf-8")
    except UnicodeDecodeError:
        return ""
    finally:
        if out_blob.pbData:
            ctypes.windll.kernel32.LocalFree(out_blob.pbData)


class SearchError(RuntimeError):
    """Raised when a search query or provider configuration fails."""


class NoSearchResultsError(SearchError):
    """Raised when every search attempt for a query came back empty."""


PROVIDER_LABELS = {
    "duckduckgo": "DuckDuckGo",
    "ddgs": "DDGS",
    "google_free": "Google (Free)",
    "searxng": "SearXNG",
    "tavily": "Tavily",
}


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
            "defaultProvider": "ddgs",
            "maxResults": 5,
            "includeWikipedia": False,
            "searxngUrl": DEFAULT_SEARXNG_URL,
            "tavilyUrl": DEFAULT_TAVILY_URL,
            "tavilyApiKey": "",
        }

    def get_raw(self) -> dict[str, object]:
        cfg = self._defaults()
        with self._lock:
            if self.path.is_file():
                try:
                    raw = self.path.read_text(encoding="utf-8")
                    loaded = json.loads(raw)
                    if isinstance(loaded, dict):
                        for key in cfg:
                            if key in loaded and loaded[key] is not None:
                                cfg[key] = loaded[key]
                        saved_key = str(cfg.get("tavilyApiKey") or "")
                        if saved_key and not saved_key.startswith((_SECRET_PREFIX, "base64:")):
                            cfg["tavilyApiKey"] = _protect_secret(saved_key)
                            migrated = dict(cfg)
                            tmp = self.path.with_suffix(".tmp")
                            tmp.write_text(json.dumps(migrated, indent=2), encoding="utf-8")
                            tmp.replace(self.path)
                        elif saved_key:
                            cfg["tavilyApiKey"] = _unprotect_secret(saved_key)
                except json.JSONDecodeError:
                    backup = self.path.with_name(
                        f"{self.path.stem}.{int(time.time())}.damaged.bak"
                    )
                    try:
                        backup.write_text(raw, encoding="utf-8")
                    except OSError:
                        pass
                except OSError:
                    return cfg
        if cfg["defaultProvider"] not in PROVIDERS:
            cfg["defaultProvider"] = "ddgs"
        elif cfg["defaultProvider"] == "auto":
            cfg["defaultProvider"] = "ddgs"
        cfg["maxResults"] = max(1, min(10, int(cfg.get("maxResults") or 5)))
        cfg["includeWikipedia"] = bool(cfg.get("includeWikipedia", False))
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
                {"id": "duckduckgo", "label": "DuckDuckGo (Free)"},
                {"id": "ddgs", "label": "DDGS (Auto Meta-Search)"},
                {"id": "google_free", "label": "Google (Free via ddgs)"},
                {"id": "searxng", "label": "SearXNG (Local / Self-hosted)"},
                {"id": "tavily", "label": "Tavily (Keyless or API Key)"},
            ],
        }

    def update(self, patch: dict[str, object]) -> dict[str, object]:
        current = self.get_raw()

        if "defaultProvider" in patch:
            prov = str(patch["defaultProvider"] or "").strip()
            if prov not in PROVIDERS:
                raise SearchError(f"Unsupported provider '{prov}'.")
            if prov == "auto":
                prov = "ddgs"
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
            raw_key = str(patch["tavilyApiKey"]).strip()
            current["tavilyApiKey"] = _protect_secret(raw_key) if raw_key else ""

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

    if backend == "duckduckgo":
        from ddgs.engines.duckduckgo import Duckduckgo

        # ddgs 9.16.1 applies this class mapping to its HTTP client when creating the engine.
        if Duckduckgo.headers_update != _DUCKDUCKGO_HEADERS:
            Duckduckgo.headers_update = dict(_DUCKDUCKGO_HEADERS)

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
    parsed_url = urllib.parse.urlsplit(clean_url)
    official_tavily = parsed_url.scheme == "https" and parsed_url.hostname == "api.tavily.com"
    if official_tavily and not effective_key:
        raise SearchError("Tavily requires an API key for api.tavily.com. Add one in Search settings or set TAVILY_API_KEY.")
    loopback_tavily = parsed_url.hostname in {"127.0.0.1", "localhost", "::1"}
    if effective_key and not official_tavily and not loopback_tavily:
        effective_key = ""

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
    safe_query = sanitize_search_query(raw_query)
    effective_query = (distill_search_query(safe_query) if distill else safe_query)[:300]

    cfg = config_store.get_raw()
    provider = (provider_override or str(cfg["defaultProvider"])).strip()
    if provider not in PROVIDERS:
        raise SearchError(f"Unsupported search provider '{provider}'.")
    if provider == "auto":
        provider = "ddgs"

    limit = int(cfg["maxResults"])
    include_wiki = bool(cfg["includeWikipedia"])
    warnings: list[str] = []
    if _FILTERED_MARKER in safe_query:
        warnings.append("Common sensitive-looking values were removed before the search.")
    used_provider = provider

    def _search_with(name: str, text: str) -> list[dict[str, str]]:
        try:
            if name == "duckduckgo":
                return search_ddgs_backend(text, backend="duckduckgo", limit=limit)
            if name == "google_free":
                return search_ddgs_backend(text, backend="google", limit=limit)
            if name == "ddgs":
                return search_ddgs_backend(text, backend="auto", limit=limit)
            if name == "searxng":
                return search_searxng(text, base_url=str(cfg["searxngUrl"]), limit=limit)
            return search_tavily(
                text,
                endpoint_url=str(cfg["tavilyUrl"]),
                api_key=str(cfg.get("tavilyApiKey") or ""),
                limit=limit,
            )
        except SearchError as exc:
            if "no results" in str(exc).lower():
                return []
            raise

    primary = _search_with(provider, effective_query)
    keyword_query = " ".join(distill_search_query(safe_query).split()[:5])[:300]
    if not primary and keyword_query and keyword_query != effective_query:
        effective_query = keyword_query
        primary = _search_with(provider, effective_query)

    wiki: list[dict[str, str]] = []
    if include_wiki and provider in ("duckduckgo", "google_free", "ddgs"):
        try:
            wiki = search_wikipedia(effective_query, limit=2)
        except Exception as exc:
            warnings.append(f"wikipedia: {exc}")

    if not primary and not wiki and provider not in ("ddgs", "searxng"):
        try:
            primary = _search_with("ddgs", effective_query)
        except SearchError as exc:
            warnings.append(f"ddgs: {exc}")
        if primary:
            used_provider = "ddgs"
            warnings.append(
                f"{PROVIDER_LABELS.get(provider, provider)} found nothing, so this search was sent to DDGS (auto-meta) instead."
            )

    seen: set[str] = set()
    merged: list[dict[str, str]] = []
    for item in [*primary, *wiki]:
        if item["url"] in seen:
            continue
        seen.add(item["url"])
        merged.append(item)

    if not merged:
        detail = f" ({'; '.join(warnings)})" if warnings else ""
        raise NoSearchResultsError(f"No search results found via {provider}{detail}.")

    return {
        "query": effective_query,
        "provider": used_provider,
        "fallbackFrom": provider if used_provider != provider else None,
        "results": merged,
        "contextText": format_search_context(effective_query, merged),
        "warnings": warnings,
        "snippetBased": True,
    }
