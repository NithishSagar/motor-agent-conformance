"""Check that every clause quote in the registry appears verbatim in the published pages."""

from __future__ import annotations

import html
import re
import urllib.request
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from html.parser import HTMLParser

from .clauses import CLAUSES, STANDARDS, Clause

_SKIP = {"script", "style", "noscript", "svg", "nav"}
# Only block-level boundaries become spaces; inline tags (em, code, a, strong) join text as-is.
_BLOCK = {
    "address",
    "article",
    "aside",
    "blockquote",
    "br",
    "dd",
    "div",
    "dl",
    "dt",
    "figcaption",
    "figure",
    "footer",
    "h1",
    "h2",
    "h3",
    "h4",
    "h5",
    "h6",
    "header",
    "hr",
    "li",
    "main",
    "ol",
    "p",
    "pre",
    "section",
    "table",
    "tbody",
    "td",
    "tfoot",
    "th",
    "thead",
    "tr",
    "ul",
}
_ZERO_WIDTH_CODEPOINTS = (0x200B, 0x200C, 0x200D, 0xFEFF)
_ZERO_WIDTH = re.compile("[" + "".join(map(chr, _ZERO_WIDTH_CODEPOINTS)) + "]")
_SPACE = re.compile(r"\s+")


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in _SKIP:
            self._skip += 1
        if tag in _BLOCK:
            self.parts.append(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP and self._skip:
            self._skip -= 1
        if tag in _BLOCK:
            self.parts.append(" ")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def normalise(text: str) -> str:
    """Collapse whitespace and drop zero-width characters, so markup does not affect matching."""
    return _SPACE.sub(" ", _ZERO_WIDTH.sub("", html.unescape(text))).strip()


def html_to_text(page_html: str) -> str:
    parser = _TextExtractor()
    parser.feed(page_html)
    return normalise("".join(parser.parts))


def fetch(url: str, timeout: float = 30.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "conformance-harness/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8")


@dataclass(frozen=True)
class QuoteCheck:
    clause: Clause
    found: bool


def check_quotes(
    page_text_by_standard: dict[str, str], clauses: Iterable[Clause] | None = None
) -> list[QuoteCheck]:
    """Pure check: given already-extracted page text per standard key, test each quote."""
    clauses = list(CLAUSES.values()) if clauses is None else list(clauses)
    return [
        QuoteCheck(c, normalise(c.quote) in page_text_by_standard.get(c.standard, ""))
        for c in clauses
    ]


def check_versions(page_text_by_standard: dict[str, str]) -> dict[str, bool]:
    """Each page's status block must still show the version and date the registry cites."""
    out = {}
    for key, std in STANDARDS.items():
        text = page_text_by_standard.get(key, "")
        out[key] = f"Version {std.version}" in text and f"This version {std.date}" in text
    return out


def verify_live(
    fetcher: Callable[[str], str] = fetch,
) -> tuple[list[QuoteCheck], dict[str, bool]]:
    texts = {key: html_to_text(fetcher(std.url)) for key, std in STANDARDS.items()}
    return check_quotes(texts), check_versions(texts)
