"""Simple best-effort external search adapter (Bing RSS + supplementary Wikipedia API)."""

from __future__ import annotations

import html
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

_USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; ARM64) GenieChatX/1.0"
_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")
_WORD_RE = re.compile(r"[a-z0-9]+")
_FILLER_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "could", "describe",
    "did", "do", "does", "explain", "for", "from", "give", "how", "i", "in", "is",
    "it", "me", "of", "on", "or", "please", "summarize", "tell", "that", "the",
    "their", "this", "to", "what", "when", "where", "which", "who", "why", "with",
    "would", "you", "your",
}


class SearchError(RuntimeError):
    """Raised when a search query is invalid or all external search sources fail."""


def _clean_text(raw: str, max_len: int = 300) -> str:
    unescaped = html.unescape(raw or "")
    no_tags = _TAG_RE.sub(" ", unescaped)
    collapsed = _SPACE_RE.sub(" ", no_tags).strip()
    if len(collapsed) > max_len:
        return collapsed[: max_len - 1].rstrip() + "…"
    return collapsed


def extract_keywords(query: str) -> list[str]:
    """Extract meaningful lowercase tokens from a user question."""
    tokens = _WORD_RE.findall((query or "").lower())
    meaningful = [tok for tok in tokens if tok not in _FILLER_WORDS and len(tok) > 1]
    return meaningful if meaningful else tokens


def _relevance_score(keywords: list[str], title: str, snippet: str, url: str) -> int:
    if not keywords:
        return 0
    haystack = f"{title} {snippet} {url}".lower()
    title_low = title.lower()
    score = 0
    for kw in keywords:
        if kw in title_low:
            score += 3
        elif kw in haystack:
            score += 1
    return score


def _fetch_bytes(url: str, timeout: float = 8.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def parse_bing_rss(xml_bytes: bytes, limit: int = 8) -> list[dict[str, str]]:
    """Parse Bing RSS XML results into normalized snippet items."""
    root = ET.fromstring(xml_bytes)
    results: list[dict[str, str]] = []
    for item in root.findall("./channel/item"):
        title = _clean_text(item.findtext("title") or "", max_len=140)
        link = (item.findtext("link") or "").strip()
        desc = _clean_text(item.findtext("description") or "", max_len=260)
        if not title or not link:
            continue
        if not (link.startswith("http://") or link.startswith("https://")):
            continue
        results.append(
            {
                "title": title,
                "url": link,
                "snippet": desc,
                "source": "bing_rss",
            }
        )
        if len(results) >= limit:
            break
    return results


def parse_wikipedia_response(json_bytes: bytes, limit: int = 2) -> list[dict[str, str]]:
    """Parse Wikipedia MediaWiki API search + intro extract response."""
    payload = json.loads(json_bytes.decode("utf-8"))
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
        title = _clean_text(str(page.get("title") or ""), max_len=140)
        page_id = page.get("pageid")
        extract = _clean_text(str(page.get("extract") or ""), max_len=420)
        full_url = str(
            page.get("fullurl")
            or (f"https://en.wikipedia.org/?curid={page_id}" if page_id else "")
        )
        if not title or not full_url or not extract:
            continue
        results.append(
            {
                "title": f"{title} — Wikipedia",
                "url": full_url,
                "snippet": extract,
                "source": "wikipedia",
            }
        )
        if len(results) >= limit:
            break
    return results


def search_bing_rss(query: str, *, limit: int = 8, timeout: float = 8.0) -> list[dict[str, str]]:
    """Query Bing RSS feed (best-effort; independent of retired Bing Search API)."""
    encoded = urllib.parse.urlencode({"q": query, "format": "rss"})
    url = f"https://www.bing.com/search?{encoded}"
    return parse_bing_rss(_fetch_bytes(url, timeout=timeout), limit=limit)


def search_wikipedia(query: str, *, limit: int = 2, timeout: float = 8.0) -> list[dict[str, str]]:
    """Query Wikipedia API as supplementary encyclopedia context."""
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
            "exchars": "500",
            "inprop": "url",
            "format": "json",
            "utf8": "1",
        }
    )
    url = f"https://en.wikipedia.org/w/api.php?{params}"
    return parse_wikipedia_response(_fetch_bytes(url, timeout=timeout), limit=limit)


def format_search_context(query: str, results: list[dict[str, str]]) -> str:
    """Format search snippets into a numbered context block for the LLM."""
    if not results:
        return ""
    lines = [f"Search snippets (best-effort) for query: {query}"]
    for idx, item in enumerate(results, start=1):
        lines.append(f"[{idx}] {item['title']} ({item['url']})")
        if item.get("snippet"):
            lines.append(item["snippet"])
        lines.append("")
    return "\n".join(lines).strip()


def search_external(
    query: str,
    *,
    max_web: int = 4,
    max_wiki: int = 2,
    timeout: float = 8.0,
) -> dict[str, object]:
    """Run best-effort web snippet search using only the distilled query string."""
    clean_query = _SPACE_RE.sub(" ", (query or "")).strip()
    if not clean_query:
        raise SearchError("Search query cannot be empty")
    if len(clean_query) > 300:
        clean_query = clean_query[:300]

    keywords = extract_keywords(clean_query)
    warnings: list[str] = []
    web_results: list[dict[str, str]] = []
    wiki_results: list[dict[str, str]] = []

    with ThreadPoolExecutor(max_workers=2) as pool:
        web_fut = pool.submit(search_bing_rss, clean_query, limit=max_web * 2, timeout=timeout)
        wiki_fut = pool.submit(search_wikipedia, clean_query, limit=max_wiki, timeout=timeout)

        try:
            web_results = web_fut.result()
        except Exception as exc:
            warnings.append(f"Bing RSS unavailable ({exc})")

        try:
            wiki_results = wiki_fut.result()
        except Exception as exc:
            warnings.append(f"Wikipedia unavailable ({exc})")

    if len(warnings) == 2:
        raise SearchError(f"External search failed ({'; '.join(warnings)})")

    web_ranked = sorted(
        web_results,
        key=lambda r: _relevance_score(keywords, r["title"], r["snippet"], r["url"]),
        reverse=True,
    )[:max_web]

    seen_urls: set[str] = set()
    merged: list[dict[str, str]] = []
    for item in [*web_ranked, *wiki_results]:
        url = item["url"]
        if url in seen_urls:
            continue
        seen_urls.add(url)
        merged.append(item)

    if not merged and not warnings:
        warnings.append("No external search snippets matched this query.")

    return {
        "query": clean_query,
        "results": merged,
        "contextText": format_search_context(clean_query, merged),
        "warnings": warnings,
        "snippetBased": True,
        "notice": "Best-effort search snippets (Bing RSS + supplementary Wikipedia); verify permitted use for non-personal use.",
    }
