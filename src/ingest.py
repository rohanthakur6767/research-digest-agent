"""Source ingestion: fetch / read, clean, normalize, and record metadata.

Implements the robustness requirements from the spec:
- fetch failures and unreachable URLs are skipped safely (status="failed")
- empty / whitespace-only content is skipped (status="empty")
- duplicate sources (same URL or byte-identical text) are flagged (status="duplicate")
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

try:
    from bs4 import BeautifulSoup
    _HAS_BS4 = True
except Exception:  # pragma: no cover - exercised only when bs4 is absent
    _HAS_BS4 = False


@dataclass
class Source:
    """A single ingested source plus its metadata and processing status."""
    source: str
    title: Optional[str] = None
    text: str = ""
    length: int = 0
    word_count: int = 0
    content_hash: str = ""
    status: str = "ok"          # ok | empty | failed | duplicate
    error: Optional[str] = None


_WS = re.compile(r"[ \t\f\v]+")


def normalize_text(text: str) -> str:
    """Collapse intra-line whitespace and drop blank lines."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [_WS.sub(" ", ln).strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if ln]
    return "\n".join(lines).strip()


def _strip_html(raw: str) -> tuple[Optional[str], str]:
    """Return (title, visible_text) for an HTML string."""
    if not _HAS_BS4:  # pragma: no cover
        return None, re.sub(r"<[^>]+>", " ", raw)
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup(["script", "style", "noscript", "template", "svg", "header", "footer", "nav"]):
        tag.decompose()
    title = None
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    text = soup.get_text(separator="\n")
    return title, text


def _looks_like_html(name: str, raw: str) -> bool:
    if name.lower().endswith((".html", ".htm")):
        return True
    head = raw[:512].lower()
    return "<html" in head or "<!doctype html" in head or "<body" in head


def default_fetch(url: str, timeout: int = 15) -> str:
    """Fetch a URL and return the raw body. Raises on any network/HTTP failure."""
    import requests
    headers = {"User-Agent": "ResearchDigestAgent/1.0 (+https://example.local)"}
    resp = requests.get(url, timeout=timeout, headers=headers)
    resp.raise_for_status()
    return resp.text


def _make_source(name: str, raw: str, is_html: bool) -> Source:
    if is_html:
        title, text = _strip_html(raw)
    else:
        title, text = None, raw
    text = normalize_text(text)
    if not text:
        return Source(source=name, title=title, status="empty", error="no extractable text")
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return Source(
        source=name, title=title, text=text,
        length=len(text), word_count=len(text.split()),
        content_hash=h, status="ok",
    )


def _flag_if_duplicate(src: Source, seen_hashes: set[str]) -> None:
    if src.status != "ok":
        return
    if src.content_hash in seen_hashes:
        src.status = "duplicate"
        src.error = "duplicate content"
    else:
        seen_hashes.add(src.content_hash)


def ingest_urls(urls: Iterable[str],
                fetcher: Callable[[str], str] = default_fetch) -> list[Source]:
    """Ingest a list of URLs. `fetcher` is injectable for testing."""
    out: list[Source] = []
    seen_urls: set[str] = set()
    seen_hashes: set[str] = set()
    for url in urls:
        url = (url or "").strip()
        if not url or url.startswith("#"):
            continue
        if url in seen_urls:
            out.append(Source(source=url, status="duplicate", error="duplicate url"))
            continue
        seen_urls.add(url)
        try:
            raw = fetcher(url)
        except Exception as exc:  # deliberately swallow & record, never crash the run
            out.append(Source(source=url, status="failed", error=f"{type(exc).__name__}: {exc}"))
            continue
        src = _make_source(url, raw, is_html=True)
        _flag_if_duplicate(src, seen_hashes)
        out.append(src)
    return out


def ingest_folder(folder: str) -> list[Source]:
    """Ingest every .txt/.html/.md file in a folder (sorted for determinism)."""
    if not os.path.isdir(folder):
        raise NotADirectoryError(folder)
    out: list[Source] = []
    seen_hashes: set[str] = set()
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if not os.path.isfile(path):
            continue
        if not name.lower().endswith((".txt", ".html", ".htm", ".md")):
            continue
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                raw = fh.read()
        except Exception as exc:  # unreadable file -> skip safely
            out.append(Source(source=path, status="failed", error=f"{type(exc).__name__}: {exc}"))
            continue
        src = _make_source(path, raw, is_html=_looks_like_html(name, raw))
        if not src.title:
            src.title = os.path.splitext(name)[0]
        _flag_if_duplicate(src, seen_hashes)
        out.append(src)
    return out
