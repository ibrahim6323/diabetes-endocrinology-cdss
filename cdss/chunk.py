"""Day 1 — section-aware chunking.

Rules, in order of priority:
  * never merge across a top-level section boundary (a chunk belongs to exactly
    one guideline section, so its citation is unambiguous);
  * small sibling leaves (NICE bookmarks one recommendation at a time) are
    merged up to `target_chars` so a chunk is a coherent unit of advice;
  * long sections are split on paragraph boundaries with overlap;
  * every chunk records the page range it actually covers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict

from .parse import ParsedDoc, Section, recommendation_ids

PARA_RE = re.compile(r"\n\s*\n")

GLOSSARY_RE = re.compile(r"terms used in this guideline|glossary|definitions", re.I)
RESEARCH_RE = re.compile(r"recommendations? for research|research recommendation", re.I)
RATIONALE_RE = re.compile(
    r"why the committee made|rationale and impact|how the recommendations? might affect practice",
    re.I)


def _content_type(section_path: list[str], section_title: str, text: str,
                  rec_ids: list[str]) -> str:
    """Coarse label so later layers can prefer recommendations over commentary."""
    joined = " ".join(section_path + [section_title])
    if GLOSSARY_RE.search(joined):
        return "glossary"
    if RESEARCH_RE.search(joined):
        return "research"
    if RATIONALE_RE.search(joined) or RATIONALE_RE.search(text[:200]):
        return "rationale"
    if rec_ids or re.match(r"^\d+\.\d+", section_title.strip()):
        return "recommendation"
    return "other"


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    ref: str
    publisher: str
    source_url: str
    landing_page: str
    last_updated: str
    section_path: list[str]
    section_title: str
    section_number: str
    content_type: str
    recommendation_ids: list[str]
    page_start: int
    page_end: int
    char_start: int          # offset into the parsed document text
    char_end: int
    chunk_index: int
    n_chars: int
    n_words: int
    text: str
    citation: str

    def to_dict(self) -> dict:
        return asdict(self)


def _page_of(doc: ParsedDoc, offset: int) -> int:
    for span in doc.pages:
        if span["start"] <= offset < span["end"]:
            return span["page"]
    return doc.pages[-1]["page"] if doc.pages else 1


def _citation(ref: str, section_number: str, section_title: str,
              page_start: int, page_end: int, parent: str = "") -> str:
    pages = f"p.{page_start}" if page_start == page_end else f"pp.{page_start}-{page_end}"
    label = section_title.strip()
    if section_number and label.startswith(section_number):
        # Bookmarks that are bare recommendation numbers carry no words of their
        # own; name them after the section they sit in.
        label = label[len(section_number):].strip(" .-") or parent.strip()
    head = f"{ref} §{section_number}" if section_number else ref
    return re.sub(r"\s{2,}", " ", f"{head} {label}, {pages}").strip()


def _tail(text: str, overlap: int) -> str:
    """Overlap window snapped to a sentence, then word, boundary."""
    if overlap <= 0 or not text:
        return ""
    window = text[-overlap:]
    sentence = re.search(r"(?<=[.:;])\s+", window)
    if sentence:
        return window[sentence.end():]
    space = window.find(" ")
    return window[space + 1:] if space != -1 else window


def _split_long(text: str, start_offset: int, target: int, overlap: int) -> list[tuple[str, int]]:
    """(text, offset) pieces, splitting on paragraphs then hard-wrapping."""
    paras = []
    pos = 0
    for m in PARA_RE.finditer(text):
        paras.append((text[pos:m.start()], start_offset + pos))
        pos = m.end()
    paras.append((text[pos:], start_offset + pos))
    paras = [(p, o) for p, o in paras if p.strip()]

    pieces: list[tuple[str, int]] = []
    buf, buf_off = "", None
    for para, off in paras:
        if buf and len(buf) + len(para) + 2 > target:
            pieces.append((buf.strip(), buf_off))
            tail = _tail(buf, overlap)
            buf = (tail + "\n\n" + para) if tail else para
            buf_off = off - len(tail)
        else:
            if not buf:
                buf, buf_off = para, off
            else:
                buf += "\n\n" + para
    if buf.strip():
        pieces.append((buf.strip(), buf_off))

    # A single paragraph longer than the target still needs cutting.
    final: list[tuple[str, int]] = []
    for piece, off in pieces:
        if len(piece) <= target * 1.6:
            final.append((piece, off))
            continue
        step = max(200, target - overlap)
        i = 0
        while i < len(piece):
            end = min(len(piece), i + target)
            if end < len(piece):  # cut back to the last word boundary
                space = piece.rfind(" ", i + step // 2, end)
                if space != -1:
                    end = space
            part = piece[i:end]
            lead = len(part) - len(part.lstrip())
            if part.strip():
                final.append((part.strip(), off + i + lead))
            if end >= len(piece):
                break
            nxt = max(end - overlap, i + 1)
            space = piece.find(" ", nxt)
            i = space + 1 if space != -1 and space - nxt < 40 else nxt
    return final


GROUP_DEPTH = 3  # document > chapter > numbered section


def _key(sec: Section) -> tuple[str, ...]:
    return tuple(sec.path[:GROUP_DEPTH])


def _compatible(a: tuple[str, ...], b: tuple[str, ...]) -> tuple[str, ...] | None:
    """Same numbered section, or a chapter heading and the section beneath it."""
    short, long_ = (a, b) if len(a) <= len(b) else (b, a)
    return long_ if long_[:len(short)] == short else None


def chunk_document(doc: ParsedDoc, meta: dict, *, target_chars: int = 1100,
                   overlap_chars: int = 150, min_chars: int = 250,
                   drop_front_matter: bool = True) -> list[Chunk]:
    sections: list[Section] = [
        s for s in doc.sections
        if s.text.strip() and not (drop_front_matter and s.is_front_matter)
    ]

    # Group consecutive sections that live under the same numbered section,
    # up to the target size. Chapter headings merge into the section below them.
    groups: list[list[Section]] = []
    keys: list[tuple[str, ...]] = []
    for sec in sections:
        key = _key(sec)
        if groups:
            merged_key = _compatible(keys[-1], key)
            size = sum(len(s.text) + 2 for s in groups[-1])
            if merged_key is not None and (size < min_chars or size + len(sec.text) <= target_chars):
                groups[-1].append(sec)
                keys[-1] = merged_key
                continue
        groups.append([sec])
        keys.append(key)

    chunks: list[Chunk] = []
    for group, key in zip(groups, keys):
        head = group[0]
        text = "\n\n".join(s.text for s in group).strip()
        if not text:
            continue
        # Title the chunk by the numbered section the group belongs to.
        titled = next((s for s in group if s.section_number), head)
        if len(group) > 1:
            section_title = key[-1]
            section_number = titled.section_number if titled.title == key[-1] else ""
            path = list(key)
        else:
            section_title = head.title
            section_number = head.section_number
            path = head.path

        for piece, offset in _split_long(text, head.start, target_chars, overlap_chars):
            page_start = _page_of(doc, offset)
            page_end = _page_of(doc, offset + len(piece) - 1)
            if page_end < page_start:
                page_end = page_start
            idx = len(chunks)
            rec_ids = recommendation_ids(piece)
            chunks.append(Chunk(
                chunk_id=f"{doc.doc_id}#{idx:04d}",
                doc_id=doc.doc_id,
                doc_title=meta["title"],
                ref=meta["ref"],
                publisher=meta["publisher"],
                source_url=meta["url"],
                landing_page=meta["landing_page"],
                last_updated=meta["last_updated"],
                section_path=path,
                section_title=section_title,
                section_number=section_number,
                content_type=_content_type(path, section_title, piece, rec_ids),
                recommendation_ids=rec_ids,
                page_start=page_start,
                page_end=page_end,
                char_start=offset,
                char_end=offset + len(piece),
                chunk_index=idx,
                n_chars=len(piece),
                n_words=len(piece.split()),
                text=piece,
                citation=_citation(meta["ref"], section_number, section_title,
                                   page_start, page_end,
                                   parent=path[-2] if len(path) > 1 else ""),
            ))
    return _absorb_tiny(chunks, min_chars)


def _absorb_tiny(chunks: list[Chunk], min_chars: int) -> list[Chunk]:
    """Fold heading-only leftovers into the preceding chunk, drop exact
    duplicates (NICE repeats some standing text verbatim), and renumber."""
    floor = max(60, min_chars // 3)
    out: list[Chunk] = []
    seen: set[str] = set()
    for chunk in chunks:
        if out and chunk.n_chars < floor:
            prev = out[-1]
            prev.text = f"{prev.text}\n\n{chunk.text}".strip()
            prev.n_chars = len(prev.text)
            prev.n_words = len(prev.text.split())
            prev.page_end = max(prev.page_end, chunk.page_end)
            prev.char_end = max(prev.char_end, chunk.char_end)
            prev.recommendation_ids = list(
                dict.fromkeys(prev.recommendation_ids + chunk.recommendation_ids))
            prev.citation = _citation(
                prev.ref, prev.section_number, prev.section_title,
                prev.page_start, prev.page_end,
                parent=prev.section_path[-2] if len(prev.section_path) > 1 else "")
            continue
        fingerprint = " ".join(chunk.text.split()).lower()
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        out.append(chunk)

    for i, chunk in enumerate(out):
        chunk.chunk_index = i
        chunk.chunk_id = f"{chunk.doc_id}#{i:04d}"
    return out
