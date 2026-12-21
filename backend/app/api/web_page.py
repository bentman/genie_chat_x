"""Fetch a public web page and reduce it to plain text for the model to read."""

from __future__ import annotations

import http.client
import ipaddress
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser

from app.api.search import _USER_AGENT

PAGE_TIMEOUT_SECONDS = 10.0
PAGE_MAX_BYTES = 2 * 1024 * 1024
_ALLOWED_CONTENT_TYPES = ("text/html", "text/plain")
_READER_CONTENT_TYPES = ("text/markdown", "text/plain")
_READER_UNSUPPORTED: set[str] = set()
_URL_IN_TEXT_RE = re.compile(r"https?://[^\s<>\"'`]+", re.IGNORECASE)


class PageFetchError(RuntimeError):
    """Raised when a page cannot or must not be opened."""


def _is_public_ip(raw_ip: str) -> bool:
    try:
        ip = ipaddress.ip_address(raw_ip.split("%", 1)[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


def check_url_allowed(url: str) -> str:
    """Return the URL if it may be fetched; raise PageFetchError for local, private, or non-web addresses."""
    try:
        parts = urllib.parse.urlsplit(str(url or "").strip())
        port = parts.port
    except ValueError as exc:
        raise PageFetchError("That link is not a valid web address.") from exc
    if parts.scheme.lower() not in ("http", "https"):
        raise PageFetchError("Only http and https web pages can be opened.")
    host = (parts.hostname or "").rstrip(".").lower()
    if not host:
        raise PageFetchError("That link has no website name.")
    if host == "localhost" or host.endswith(".localhost"):
        raise PageFetchError("Pages on this computer or local network cannot be opened.")
    try:
        ipaddress.ip_address(host)
        literal_ip = True
    except ValueError:
        literal_ip = False
    if literal_ip:
        addresses = [host]
    else:
        try:
            infos = socket.getaddrinfo(host, port or (443 if parts.scheme.lower() == "https" else 80), proto=socket.IPPROTO_TCP)
        except (socket.gaierror, UnicodeError, OSError) as exc:
            raise PageFetchError(f"Could not find the website '{host}'.") from exc
        addresses = [str(info[4][0]) for info in infos]
    if not addresses or not all(_is_public_ip(a) for a in addresses):
        raise PageFetchError("Pages on this computer or local network cannot be opened.")
    return url


def _guarded_create_connection(address, *args, **kwargs):  # type: ignore[no-untyped-def]
    sock = socket.create_connection(address, *args, **kwargs)
    try:
        peer = sock.getpeername()[0]
    except OSError:
        sock.close()
        raise
    if not _is_public_ip(str(peer)):
        sock.close()
        raise PageFetchError("Pages on this computer or local network cannot be opened.")
    return sock


class _GuardedHTTPConnection(http.client.HTTPConnection):
    def __init__(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
        super().__init__(*args, **kwargs)
        self._create_connection = _guarded_create_connection


class _GuardedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, *args, **kwargs) -> None:  # type: ignore[no-untyped-def]
        super().__init__(*args, **kwargs)
        self._create_connection = _guarded_create_connection


class _GuardedHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req):  # type: ignore[no-untyped-def]
        return self.do_open(_GuardedHTTPConnection, req)


class _GuardedHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):  # type: ignore[no-untyped-def]
        return self.do_open(_GuardedHTTPSConnection, req, context=self._context)


class _GuardedRedirectHandler(urllib.request.HTTPRedirectHandler):
    max_redirections = 5

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        check_url_allowed(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _build_opener() -> urllib.request.OpenerDirector:
    # No proxy: the address checks must see the real destination.
    return urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        _GuardedHTTPHandler(),
        _GuardedHTTPSHandler(),
        _GuardedRedirectHandler(),
    )


class _PageTextParser(HTMLParser):
    _SKIP_TAGS = {"script", "style", "noscript", "template", "svg", "nav", "header", "footer"}
    _BLOCK_TAGS = {
        "p", "div", "br", "li", "ul", "ol", "tr", "table", "section", "article", "main",
        "h1", "h2", "h3", "h4", "h5", "h6", "blockquote", "pre", "dd", "dt", "figcaption", "hr",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self.title = ""
        self._parts: list[str] = []

    def handle_starttag(self, tag, attrs):  # type: ignore[no-untyped-def]
        if tag in self._SKIP_TAGS:
            self._skip_depth += 1
        elif tag == "title":
            self._in_title = True
        elif tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_startendtag(self, tag, attrs):  # type: ignore[no-untyped-def]
        if tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag):  # type: ignore[no-untyped-def]
        if tag in self._SKIP_TAGS:
            if self._skip_depth > 0:
                self._skip_depth -= 1
        elif tag == "title":
            self._in_title = False
        elif tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data):  # type: ignore[no-untyped-def]
        if self._in_title:
            self.title += data
        elif self._skip_depth == 0:
            self._parts.append(data)

    def text(self) -> str:
        return _tidy_text("".join(self._parts))


def _tidy_text(raw: str) -> str:
    lines = [" ".join(line.split()) for line in raw.splitlines()]
    out: list[str] = []
    for line in lines:
        if line or (out and out[-1]):
            out.append(line)
    return "\n".join(out).strip()


def extract_page_text(body: str, content_type: str) -> tuple[str, str]:
    """Return (title, text) from an HTML or plain-text page body."""
    if content_type == "text/plain":
        return "", _tidy_text(body)
    parser = _PageTextParser()
    parser.feed(body)
    parser.close()
    return " ".join(parser.title.split()), parser.text()


def _fetch_via_searxng_reader(url: str, searxng_url: str) -> dict[str, str] | None:
    """Try `<searxng_url>/read?url=...`; return None to fall back to direct fetch."""
    base = str(searxng_url or "").strip().rstrip("/")
    if not base or base in _READER_UNSUPPORTED:
        return None
    req = urllib.request.Request(
        f"{base}/read?url={urllib.parse.quote(url, safe='')}",
        headers={"User-Agent": _USER_AGENT, "Accept": "text/markdown, text/plain;q=0.9"},
    )
    try:
        resp = urllib.request.urlopen(req, timeout=PAGE_TIMEOUT_SECONDS)
    except urllib.error.HTTPError as exc:
        exc.close()
        if exc.code in (404, 405, 501):
            _READER_UNSUPPORTED.add(base)
        return None
    except (urllib.error.URLError, TimeoutError, socket.timeout, http.client.HTTPException, OSError, ValueError):
        return None
    try:
        content_type = resp.headers.get_content_type()
        if content_type not in _READER_CONTENT_TYPES:
            return None
        chunks: list[bytes] = []
        size = 0
        while size < PAGE_MAX_BYTES:
            chunk = resp.read(min(65536, PAGE_MAX_BYTES - size))
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
        charset = resp.headers.get_content_charset() or "utf-8"
    except (TimeoutError, socket.timeout, http.client.HTTPException, OSError):
        return None
    finally:
        resp.close()
    try:
        text = b"".join(chunks).decode(charset, errors="replace").strip()
    except LookupError:
        text = b"".join(chunks).decode("utf-8", errors="replace").strip()
    if not text:
        return None
    first_line = text.splitlines()[0].strip()
    title = first_line[2:].strip() if first_line.startswith("# ") else ""
    return {"url": url, "title": title, "text": text}


def fetch_page_text(url: str, *, searxng_url: str | None = None) -> dict[str, str]:
    """Fetch an allowed public page and return its final URL, title, and plain text."""
    check_url_allowed(url)
    if searxng_url:
        reader_page = _fetch_via_searxng_reader(url, searxng_url)
        if reader_page is not None:
            return reader_page
    req = urllib.request.Request(
        url,
        headers={"User-Agent": _USER_AGENT, "Accept": "text/html, text/plain;q=0.9"},
    )
    deadline = time.monotonic() + PAGE_TIMEOUT_SECONDS
    try:
        resp = _build_opener().open(req, timeout=PAGE_TIMEOUT_SECONDS)
    except urllib.error.HTTPError as exc:
        exc.close()
        raise PageFetchError(f"The website returned an error (HTTP {exc.code}).") from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, PageFetchError):
            raise exc.reason from exc
        raise PageFetchError(f"Could not open the page: {exc.reason}") from exc
    except (TimeoutError, socket.timeout) as exc:
        raise PageFetchError("The page took too long to respond.") from exc
    except (http.client.HTTPException, OSError, ValueError) as exc:
        raise PageFetchError(f"Could not open the page: {exc}") from exc
    try:
        content_type = resp.headers.get_content_type()
        if content_type not in _ALLOWED_CONTENT_TYPES:
            raise PageFetchError(f"That link is not a readable web page ({content_type}).")
        chunks: list[bytes] = []
        size = 0
        while size < PAGE_MAX_BYTES:
            if time.monotonic() > deadline:
                raise PageFetchError("The page took too long to download.")
            chunk = resp.read(min(65536, PAGE_MAX_BYTES - size))
            if not chunk:
                break
            chunks.append(chunk)
            size += len(chunk)
        charset = resp.headers.get_content_charset() or "utf-8"
        final_url = resp.geturl() or url
    except (TimeoutError, socket.timeout) as exc:
        raise PageFetchError("The page took too long to download.") from exc
    except (http.client.HTTPException, OSError) as exc:
        raise PageFetchError(f"Could not read the page: {exc}") from exc
    finally:
        resp.close()
    try:
        body = b"".join(chunks).decode(charset, errors="replace")
    except LookupError:
        body = b"".join(chunks).decode("utf-8", errors="replace")
    title, text = extract_page_text(body, content_type)
    if not text:
        raise PageFetchError("The page had no readable text.")
    return {"url": final_url, "title": title, "text": text}


def normalize_url(url: str) -> str:
    """Comparable form of a URL: no fragment, lowercase scheme and host, no trailing slash."""
    try:
        parts = urllib.parse.urlsplit(str(url or "").strip())
    except ValueError:
        return ""
    path = parts.path.rstrip("/")
    return urllib.parse.urlunsplit((parts.scheme.lower(), parts.netloc.lower(), path, parts.query, ""))


def urls_in_text(text: str) -> list[str]:
    """Web links written in a message, without trailing punctuation."""
    return [m.rstrip(".,;:!?)]}") for m in _URL_IN_TEXT_RE.findall(text or "")]
