"""Local document text & image attachment preparation (.pdf, .docx, plain text, images)."""

from __future__ import annotations

import base64
import io
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".csv",
    ".tsv",
    ".json",
    ".log",
    ".xml",
    ".yaml",
    ".yml",
    ".ini",
    ".cfg",
    ".py",
    ".js",
    ".ts",
    ".ps1",
    ".html",
    ".css",
}

IMAGE_MIME_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
}
MAX_IMAGE_BYTES = 6 * 1024 * 1024
DEFAULT_MAX_EXTRACT_CHARS = 1_000_000  # chat trims to the loaded context and says so
_WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


class FileExtractionError(ValueError):
    """Raised when a file cannot be parsed, is unsupported, or has no selectable text."""


def _decode_text_bytes(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _extract_docx(data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            if "word/document.xml" not in zf.namelist():
                raise FileExtractionError("Invalid .docx file: missing word/document.xml")
            xml_bytes = zf.read("word/document.xml")
    except zipfile.BadZipFile as exc:
        raise FileExtractionError("Invalid or corrupted .docx file") from exc

    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError as exc:
        raise FileExtractionError("Failed to parse .docx document XML") from exc

    paragraphs: list[str] = []
    for p_elem in root.iter(f"{_WORD_NS}p"):
        runs = [t.text for t in p_elem.iter(f"{_WORD_NS}t") if t.text]
        line = "".join(runs).strip()
        if line:
            paragraphs.append(line)
    return "\n\n".join(paragraphs)


def _extract_pdf(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise FileExtractionError(
            "PDF support requires pypdf in backend/.venv"
        ) from exc

    try:
        reader = PdfReader(io.BytesIO(data))
        pages: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(f"[Page {idx}]\n{text}")
    except Exception as exc:
        raise FileExtractionError(f"Failed to read PDF: {exc}") from exc

    combined = "\n\n".join(pages).strip()
    if not combined:
        raise FileExtractionError(
            "No selectable text found in PDF (likely a scanned or image-only PDF; OCR is not included)."
        )
    return combined


def _extract_image(clean_name: str, ext: str, data: bytes) -> dict[str, object]:
    if not data:
        raise FileExtractionError(f"'{clean_name}' is empty.")
    if len(data) > MAX_IMAGE_BYTES:
        raise FileExtractionError(
            f"Image '{clean_name}' exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MB per-image limit."
        )
    valid = (
        (ext == ".png" and data.startswith(b"\x89PNG\r\n\x1a\n"))
        or (ext in (".jpg", ".jpeg") and data.startswith(b"\xff\xd8\xff"))
        or (ext == ".gif" and (data.startswith(b"GIF87a") or data.startswith(b"GIF89a")))
        or (ext == ".webp" and len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP")
    )
    if not valid:
        raise FileExtractionError(f"'{clean_name}' is not a valid {ext} image file.")
    mime = IMAGE_MIME_TYPES[ext]
    b64 = base64.b64encode(data).decode("ascii")
    return {
        "filename": clean_name,
        "kind": "image",
        "mimeType": mime,
        "dataUrl": f"data:{mime};base64,{b64}",
        "bytes": len(data),
        "chars": 0,
        "returnedChars": 0,
        "truncated": False,
        "text": "",
    }


def extract_file_text(
    filename: str,
    data: bytes,
    *,
    max_chars: int = DEFAULT_MAX_EXTRACT_CHARS,
) -> dict[str, object]:
    """Extract normalized text or prepare an image attachment from a supported uploaded file."""
    clean_name = Path(filename or "untitled.txt").name
    ext = Path(clean_name).suffix.lower()

    if ext in IMAGE_MIME_TYPES:
        return _extract_image(clean_name, ext, data)
    if ext in TEXT_EXTENSIONS:
        raw_text = _decode_text_bytes(data)
    elif ext == ".docx":
        raw_text = _extract_docx(data)
    elif ext == ".pdf":
        raw_text = _extract_pdf(data)
    else:
        supported = ", ".join(sorted(TEXT_EXTENSIONS | {".docx", ".pdf"} | set(IMAGE_MIME_TYPES)))
        raise FileExtractionError(
            f"Unsupported file type '{ext or '(none)'}'. Supported: {supported}"
        )

    normalized = raw_text.replace("\r\n", "\n").strip()
    if not normalized:
        raise FileExtractionError(f"'{clean_name}' contains no readable text.")

    truncated = len(normalized) > max_chars
    returned_text = normalized[:max_chars] if truncated else normalized

    return {
        "filename": clean_name,
        "kind": "text",
        "chars": len(normalized),
        "returnedChars": len(returned_text),
        "truncated": truncated,
        "text": returned_text,
    }
