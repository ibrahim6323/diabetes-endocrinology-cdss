"""Day 1 — structured PDF extraction.

Guideline PDFs from NICE/WHO carry a full bookmark outline, so structure is read
from the PDF itself rather than guessed from font sizes:

  1. pypdf reads the outline  -> (title, level, page) for every section.
  2. pdfplumber reads page text -> one string per page, page spans recorded.
  3. Each outline title is located inside its page, giving an exact character
     offset; a section then runs from its offset to the next section's offset.

Every extracted section therefore knows its section path, its section number and
the page range it spans — which is what the citation layer needs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from pathlib import Path

import pdfplumber
from pypdf import PdfReader

# Front-matter bookmarks that add no clinical evidence and hurt retrieval.
FRONT_MATTER_RE = re.compile(
    r"^(contents|your responsibility|copyright|about this guideline|"
    r"update information|accreditation|finding more information|"
    r"abbreviations|acknowledg|glossary|annex|appendix)",
    re.I,
)

# "1.5.5" or "1.5" at the start of a bookmark title.
SECTION_NO_RE = re.compile(r"^(\d+(?:\.\d+)*)\s*")
# Recommendation ids inside body text, e.g. "1.5.5".
REC_ID_RE = re.compile(r"\b(\d+\.\d+\.\d+)\b")
DOTTED_LEADER_RE = re.compile(r"\.{5,}")
# Cover page / rights boilerplate — no clinical content.
COVER_RE = re.compile(r"all rights reserved|notice of rights|©\s*\w", re.I)
# Wide kerning on a heading's first letter makes extractors emit "E ducation"
# or "L ong-acting". Only repaired at the start of a line, where the artifact
# occurs — a general rule would wreck ordinary text ("a bit", "I think").
SPLIT_INITIAL_RE = re.compile(r"^([A-Z]) ([a-z]{2,})")
PAGE_NUM_RE = re.compile(r"^\s*(page\s+)?\d+\s*(of\s+\d+)?\s*$", re.I)
# Per-page rights footers survive frequency filtering when they wrap differently
# on different pages, so they are matched explicitly.
BOILERPLATE_LINE_RE = re.compile(
    r"all rights reserved|notice of rights|subject to notice|"
    r"conditions#notice-of-rights|©\s*(nice|world health)|"
    r"^www\.nice\.org\.uk/guidance/", re.I)

_QUOTES = {"‘": "'", "’": "'", "“": '"', "”": '"',
           "–": "-", "—": "-", "－": "-", " ": " "}


@dataclass
class Section:
    title: str
    level: int
    section_number: str
    path: list[str]
    start: int
    end: int
    page_start: int
    page_end: int
    text: str = ""
    is_front_matter: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ParsedDoc:
    doc_id: str
    n_pages: int
    pages: list[dict] = field(default_factory=list)     # {page, start, end, n_chars}
    sections: list[Section] = field(default_factory=list)
    text: str = ""
    dropped_running_lines: list[str] = field(default_factory=list)


def _normalise(text: str) -> tuple[str, list[int]]:
    """Whitespace/quote-normalised copy plus a map back to original offsets."""
    out: list[str] = []
    idx: list[int] = []
    prev_space = False
    for i, ch in enumerate(text):
        c = _QUOTES.get(ch, ch)
        if c.isspace():
            if prev_space:
                continue
            c, prev_space = " ", True
        else:
            prev_space = False
        out.append(c.lower())
        idx.append(i)
    return "".join(out), idx


def _page_texts(pdf_path: Path) -> list[str]:
    texts: list[str] = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            # pdfplumber's default tolerances; tightening x_tolerance splits
            # words at wide kerning ("E ducation").
            texts.append(page.extract_text() or "")
    return texts


def _strip_running_lines(pages: list[str], threshold: float = 0.35) -> tuple[list[str], list[str]]:
    """Drop headers/footers that repeat across the document, and TOC leaders."""
    def key(line: str) -> str:
        return re.sub(r"\s+", " ", line).strip().lower()

    counts: dict[str, int] = {}
    for text in pages:
        for line in {key(ln) for ln in text.splitlines() if ln.strip()}:
            counts[line] = counts.get(line, 0) + 1
    limit = max(3, int(len(pages) * threshold))
    running = {line for line, n in counts.items() if n >= limit and len(line) < 200}

    cleaned: list[str] = []
    dropped: set[str] = set()
    for text in pages:
        keep = []
        for line in text.splitlines():
            s = line.strip()
            if not s or PAGE_NUM_RE.match(s) or DOTTED_LEADER_RE.search(s):
                continue
            if key(s) in running or BOILERPLATE_LINE_RE.search(s):
                dropped.add(key(s))
                continue
            keep.append(SPLIT_INITIAL_RE.sub(r"\1\2", line.lstrip()) if line.strip()
                        else line)
        cleaned.append("\n".join(_join_dropped_capitals(keep)))
    return cleaned, sorted(dropped)


def _join_dropped_capitals(lines: list[str]) -> list[str]:
    """Rejoin a heading whose first letter was extracted onto its own line.

    Drop-capped headings come out of the PDF as "P" / "revention" on separate
    lines; left alone the section starts mid-word and so does its first chunk.
    """
    out: list[str] = []
    index = 0
    while index < len(lines):
        current = lines[index].strip()
        following = lines[index + 1].strip() if index + 1 < len(lines) else ""
        if (len(current) == 1 and current.isalpha() and current.isupper()
                and following and following[0].islower()):
            out.append(current + following)
            index += 2
            continue
        out.append(lines[index])
        index += 1
    return out


def _snap_to_word(text: str, offset: int) -> int:
    """Move an offset forward until it starts a word rather than splits one."""
    limit = len(text)
    if offset >= limit:
        return limit
    while offset < limit and offset > 0 and text[offset - 1].isalnum() and text[offset].isalnum():
        offset += 1
    return offset


def _join_dropped_capitals_across_pages(pages: list[str]) -> list[str]:
    """Rejoin a drop-capped heading split over a page break.

    The within-page repair does not see "P" as the last line of one page and
    "revention" as the first line of the next; left alone the section begins
    mid-word and so does its first chunk.
    """
    out = list(pages)
    for i in range(len(out) - 1):
        lines = out[i].splitlines()
        next_lines = out[i + 1].splitlines()
        if not lines or not next_lines:
            continue
        last, first = lines[-1].strip(), next_lines[0].strip()
        if (len(last) == 1 and last.isalpha() and last.isupper()
                and first and first[0].islower()):
            out[i] = "\n".join(lines[:-1])
            next_lines[0] = last + first
            out[i + 1] = "\n".join(next_lines)
    return out


def _outline_entries(reader: PdfReader) -> list[tuple[str, int, int]]:
    """(title, level, 0-based page) for every bookmark, in document order."""
    entries: list[tuple[str, int, int]] = []

    def walk(items, level=0):
        for item in items:
            if isinstance(item, list):
                walk(item, level + 1)
                continue
            try:
                page = reader.get_destination_page_number(item)
            except Exception:
                continue
            title = (getattr(item, "title", "") or "").strip()
            if title:
                entries.append((title, level, page))

    try:
        walk(reader.outline)
    except Exception:
        return []
    return entries


def _title_pattern(title: str) -> re.Pattern[str] | None:
    """Regex matching a bookmark title in raw page text.

    Tolerates the differences between the outline string and the rendered page:
    line wrapping inside the heading, and typographic quotes/dashes.
    """
    title = title.strip()
    if not title:
        return None
    parts: list[str] = []
    for ch in title:
        if ch.isspace():
            if parts and parts[-1] == r"\s+":
                continue
            parts.append(r"\s+")
        elif ch in "'‘’":
            parts.append(r"['‘’]")
        elif ch in "-–—":
            parts.append(r"[-–—]")
        else:
            parts.append(re.escape(ch))
    return re.compile("".join(parts), re.I)


def _locate(page_text: str, page_start: int, title: str) -> int | None:
    """Character offset of a section heading within its page.

    A heading is matched at the start of a line first. Searching for the first
    occurrence anywhere would put the chapter heading "Education" inside the
    phrase "structured education programmes" further down the page, truncating
    the section and cutting a chunk mid-word.
    """
    pattern = _title_pattern(title)
    if pattern is None:
        return None

    for match in pattern.finditer(page_text):
        line_start = page_text.rfind("\n", 0, match.start()) + 1
        if not page_text[line_start:match.start()].strip():
            return page_start + match.start()

    match = pattern.search(page_text)
    return page_start + match.start() if match else None


def parse_pdf(pdf_path: Path, doc_id: str) -> ParsedDoc:
    reader = PdfReader(str(pdf_path))
    raw_pages = _page_texts(pdf_path)
    if not any(raw_pages):  # pdfplumber found nothing usable
        raw_pages = [(p.extract_text() or "") for p in reader.pages]
    pages, dropped = _strip_running_lines(raw_pages)

    pages = _join_dropped_capitals_across_pages(pages)

    doc_text_parts: list[str] = []
    page_spans: list[dict] = []
    cursor = 0
    for i, text in enumerate(pages):
        block = text + "\n\n"
        page_spans.append({"page": i + 1, "start": cursor,
                           "end": cursor + len(block), "n_chars": len(text)})
        doc_text_parts.append(block)
        cursor += len(block)
    doc_text = "".join(doc_text_parts)

    entries = _outline_entries(reader)
    located: list[dict] = []
    last_offset = -1
    for title, level, page_no in entries:
        page_no = min(max(page_no, 0), len(pages) - 1)
        offset = _locate(pages[page_no], page_spans[page_no]["start"], title)
        if offset is None or offset <= last_offset:
            # Fallback for a heading that cannot be found on its page (it may be
            # part of a stripped running header). Nudging past the previous
            # offset can land inside a word — NG19 has two "Prevention"
            # bookmarks, and the second used to start at "revention" — so the
            # offset is snapped forward to a word boundary.
            offset = _snap_to_word(doc_text,
                                   max(page_spans[page_no]["start"], last_offset + 1))
        last_offset = offset
        located.append({"title": title, "level": level, "offset": offset})

    def page_of(offset: int) -> int:
        for span in page_spans:
            if span["start"] <= offset < span["end"]:
                return span["page"]
        return page_spans[-1]["page"] if page_spans else 1

    sections: list[Section] = []
    ancestors: dict[int, str] = {}
    for i, item in enumerate(located):
        start = item["offset"]
        end = located[i + 1]["offset"] if i + 1 < len(located) else len(doc_text)
        level = item["level"]
        ancestors[level] = item["title"]
        for deeper in [k for k in ancestors if k > level]:
            ancestors.pop(deeper)
        path = [ancestors[k] for k in sorted(ancestors)]
        m = SECTION_NO_RE.match(item["title"])
        text = doc_text[start:end].strip()
        sections.append(Section(
            title=item["title"],
            level=level,
            section_number=m.group(1) if m else "",
            path=path,
            start=start,
            end=end,
            page_start=page_of(start),
            page_end=page_of(max(start, end - 1)),
            text=text,
            is_front_matter=(any(FRONT_MATTER_RE.match(p) for p in path)
                             or (len(text) < 600 and bool(COVER_RE.search(text)))),
        ))

    if not sections:  # no outline: fall back to one section per page
        for span in page_spans:
            text = doc_text[span["start"]:span["end"]].strip()
            if text:
                sections.append(Section(
                    title=f"Page {span['page']}", level=0, section_number="",
                    path=[f"Page {span['page']}"], start=span["start"], end=span["end"],
                    page_start=span["page"], page_end=span["page"], text=text,
                ))

    return ParsedDoc(doc_id=doc_id, n_pages=len(pages), pages=page_spans,
                     sections=sections, text=doc_text, dropped_running_lines=dropped)


def recommendation_ids(text: str) -> list[str]:
    seen: dict[str, None] = {}
    for m in REC_ID_RE.finditer(text):
        seen.setdefault(m.group(1), None)
    return list(seen)
