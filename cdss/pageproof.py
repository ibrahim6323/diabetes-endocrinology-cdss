"""Prove a citation by going back to the PDF page it names.

The index cannot be used to check itself: if a chunk's page metadata is wrong,
every index-based check confirms the wrong page. So this module reopens the
original PDF, pulls the words off the cited page, and locates the quoted text
among them — optionally drawing a box around it and returning the page as an
image.

    verify_citation(...)  -> was the quote really on that page?
    render_page(...)      -> the page as an image, quote boxed in red

Run:
    python -m cdss.pageproof "How often should HbA1c be measured?"
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber

# Section numbers must survive tokenisation as one token: pdfplumber emits
# "1.5" as a single word, so splitting the chunk into "1" and "5" breaks the
# match on exactly the recommendation numbers that make a citation checkable.
WORD_RE = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
EDGE_PUNCT = ".,;:()[]•–—'’\""


def _words(text: str) -> list[str]:
    return WORD_RE.findall((text or "").lower())


def _page_token(word: str) -> str:
    return word.lower().strip(EDGE_PUNCT)


@dataclass
class PageProof:
    """Where a quote was found, if anywhere."""
    ref: str
    cited_page: int
    found_on_page: int | None = None
    matched_words: int = 0
    probe_words: int = 0
    boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    page_text: str = ""

    @property
    def verified(self) -> bool:
        return self.found_on_page is not None

    @property
    def exact_page(self) -> bool:
        return self.found_on_page == self.cited_page

    def summary(self) -> str:
        if not self.verified:
            return f"NOT FOUND — {self.ref} p.{self.cited_page}"
        where = ("on the cited page" if self.exact_page
                 else f"on p.{self.found_on_page}, not the cited p.{self.cited_page}")
        return (f"VERIFIED — {self.ref} p.{self.cited_page}: "
                f"{self.matched_words}/{self.probe_words} opening words found {where}")


def _find_run(page_words: list[dict], probe: list[str]) -> tuple[int, int]:
    """Longest prefix of `probe` appearing consecutively in the page's words.

    Returns (start index, length). Word-level matching survives the whitespace
    and line-break differences between extracted chunk text and page layout.
    """
    lowered = [_page_token(w["text"]) for w in page_words]
    best_start, best_len = -1, 0
    for start in range(len(lowered)):
        if lowered[start] != probe[0]:
            continue
        length = 0
        while (length < len(probe) and start + length < len(lowered)
               and lowered[start + length] == probe[length]):
            length += 1
        if length > best_len:
            best_start, best_len = start, length
    return best_start, best_len


def verify_citation(pdf_path: str | Path, ref: str, page_number: int, quote: str,
                    probe_len: int = 10, window: int = 1) -> PageProof:
    """Check that `quote` really appears on the cited page of the PDF.

    `window` also checks the neighbouring pages, because a chunk that straddles
    a page break legitimately starts on the page before the one it cites.
    """
    probe = _words(quote)[:probe_len]
    proof = PageProof(ref=ref, cited_page=page_number, probe_words=len(probe))
    if not probe:
        return proof

    with pdfplumber.open(str(pdf_path)) as pdf:
        candidates = [page_number] + [page_number + offset
                                      for offset in range(-window, window + 1)
                                      if offset]
        for candidate in candidates:
            if not 1 <= candidate <= len(pdf.pages):
                continue
            page = pdf.pages[candidate - 1]
            page_words = page.extract_words()
            start, length = _find_run(page_words, probe)
            # Half the opening words in sequence is far beyond coincidence.
            if length >= max(3, len(probe) // 2):
                matched = page_words[start:start + length]
                proof.found_on_page = candidate
                proof.matched_words = length
                proof.boxes = [(w["x0"], w["top"], w["x1"], w["bottom"])
                               for w in matched]
                proof.page_text = page.extract_text() or ""
                return proof
            if candidate == page_number:
                proof.page_text = page.extract_text() or ""
    return proof


def render_page(pdf_path: str | Path, page_number: int,
                boxes: list[tuple[float, float, float, float]] | None = None,
                resolution: int = 110):
    """The PDF page as a PIL image, with `boxes` outlined in red."""
    with pdfplumber.open(str(pdf_path)) as pdf:
        if not 1 <= page_number <= len(pdf.pages):
            raise ValueError(f"page {page_number} outside 1..{len(pdf.pages)}")
        page = pdf.pages[page_number - 1]
        image = page.to_image(resolution=resolution)
        if boxes:
            image.draw_rects([{"x0": b[0], "top": b[1], "x1": b[2], "bottom": b[3]}
                              for b in boxes], stroke="red", stroke_width=2)
        return image.annotated


def pdf_for(manifest: list[dict], ref: str) -> str | None:
    for entry in manifest:
        if entry["ref"].lower() == ref.lower():
            return entry["local_path"]
    return None
