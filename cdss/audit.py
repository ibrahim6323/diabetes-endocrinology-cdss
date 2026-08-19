"""Corpus data-quality audit.

Answers the questions that decide whether a retrieval problem is really an
indexing problem: how much of each document is usable text, how much is
duplicated (within a document and across the four overlapping diabetes
guidelines), and whether extraction produced broken text or lost metadata.

Near-duplicate detection uses the index's own embeddings, so "duplicate" means
duplicate *in the space retrieval actually searches* — two chunks that a query
cannot distinguish between, which is what costs precision.

Run:
    python -m cdss.audit
    python -m cdss.audit --near-dup-threshold 0.93 --json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .logging_utils import configure_console, get_logger
from .parse import parse_pdf

log = get_logger("cdss.audit")

WORD_RE = re.compile(r"[a-z0-9][a-z0-9\-/\.]*")
# Text that carries no clinical content even though it parses cleanly.
LOW_VALUE_RE = re.compile(
    r"^(see the nice guideline|for guidance on|return to recommendations|"
    r"this (section|guideline) (defines|covers)|full details|"
    r"evidence review|committee discussion|no evidence was)", re.I)
# Words split by wide kerning ("E ducation", "L ong-acting").
# The lookbehind is load-bearing: without it this fires on every possessive
# ("NICE's guideline" -> "s guideline") and on "HbA1c level" -> "c level",
# which are correct text, not extraction damage.
BROKEN_WORD_RE = re.compile(r"(?<![A-Za-z0-9'’])([b-df-hj-np-tv-z])\s([a-z]{3,})")
BULLET_ONLY_RE = re.compile(r"^[\s•\-–—\*]+$")


@dataclass
class DocAudit:
    doc_id: str
    ref: str
    pages: int = 0
    sections: int = 0
    front_matter_sections: int = 0
    chunks: int = 0
    chars: int = 0
    chars_mean: int = 0
    chars_min: int = 0
    chars_max: int = 0
    content_types: dict = field(default_factory=dict)
    low_value_chunks: int = 0
    broken_text_chunks: int = 0
    short_chunks: int = 0
    missing_metadata: int = 0
    exact_dupes_within: int = 0
    near_dupes_within: int = 0


def content_words(text: str) -> set[str]:
    return set(WORD_RE.findall((text or "").lower()))


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def load_index(index_dir: Path) -> tuple[list[dict], np.ndarray | None]:
    chunks = [json.loads(line) for line in
              (index_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
              if line.strip()]
    vectors_file = index_dir / "vectors.npy"
    vectors = np.load(vectors_file) if vectors_file.exists() else None
    if vectors is not None and len(vectors) != len(chunks):
        log.warning("vector/chunk count mismatch (%d vs %d) — skipping near-dup pass",
                    len(vectors), len(chunks))
        vectors = None
    return chunks, vectors


def audit_documents(chunks: list[dict], manifest: list[dict],
                    parse_pdfs: bool = True) -> dict[str, DocAudit]:
    """Per-document quality counters."""
    audits: dict[str, DocAudit] = {}
    by_doc: dict[str, list[dict]] = {}
    for chunk in chunks:
        by_doc.setdefault(chunk["doc_id"], []).append(chunk)

    for entry in manifest:
        doc_id = entry["doc_id"]
        mine = by_doc.get(doc_id, [])
        audit = DocAudit(doc_id=doc_id, ref=entry["ref"], chunks=len(mine))

        if parse_pdfs and Path(entry["local_path"]).exists():
            parsed = parse_pdf(Path(entry["local_path"]), doc_id)
            audit.pages = parsed.n_pages
            audit.sections = len(parsed.sections)
            audit.front_matter_sections = sum(1 for s in parsed.sections if s.is_front_matter)

        if mine:
            sizes = [c["n_chars"] for c in mine]
            audit.chars = sum(sizes)
            audit.chars_mean = int(np.mean(sizes))
            audit.chars_min, audit.chars_max = min(sizes), max(sizes)
            audit.content_types = dict(Counter(c.get("content_type", "other") for c in mine))
            audit.low_value_chunks = sum(
                1 for c in mine if LOW_VALUE_RE.match(c["text"].strip())
                or BULLET_ONLY_RE.match(c["text"].strip()))
            audit.broken_text_chunks = sum(
                1 for c in mine if len(BROKEN_WORD_RE.findall(c["text"])) >= 2)
            audit.short_chunks = sum(1 for c in mine if c["n_chars"] < 200)
            audit.missing_metadata = sum(
                1 for c in mine
                if not c.get("citation") or not c.get("section_title")
                or not isinstance(c.get("page_start"), int))

            seen: dict[str, int] = {}
            for c in mine:
                key = " ".join(c["text"].split()).lower()
                seen[key] = seen.get(key, 0) + 1
            audit.exact_dupes_within = sum(v - 1 for v in seen.values() if v > 1)

        audits[doc_id] = audit
    return audits


def find_near_duplicates(chunks: list[dict], vectors: np.ndarray,
                         threshold: float = 0.95) -> list[dict]:
    """Chunk pairs whose embeddings are closer than `threshold`.

    These are the pairs retrieval cannot tell apart: when both rank highly they
    consume two of the top-k slots for one piece of information.
    """
    pairs: list[dict] = []
    similarity = vectors @ vectors.T
    np.fill_diagonal(similarity, 0.0)
    rows, cols = np.where(np.triu(similarity) >= threshold)
    for i, j in zip(rows, cols):
        a, b = chunks[int(i)], chunks[int(j)]
        pairs.append({
            "score": round(float(similarity[i, j]), 4),
            "a": a["chunk_id"], "b": b["chunk_id"],
            "same_document": a["doc_id"] == b["doc_id"],
            "a_ref": a["ref"], "b_ref": b["ref"],
            "a_section": a.get("section_title", ""), "b_section": b.get("section_title", ""),
            "lexical_jaccard": round(jaccard(content_words(a["text"]),
                                             content_words(b["text"])), 3),
            "a_chars": a["n_chars"], "b_chars": b["n_chars"],
        })
    return sorted(pairs, key=lambda p: -p["score"])


def repeated_blocks(chunks: list[dict], min_repeats: int = 3,
                    min_chars: int = 120) -> list[dict]:
    """Paragraphs repeated verbatim across sections of the same document.

    NICE restates standing disclaimers at the head of every relevant section
    ("Recommendations in this section that cover DPP-4 inhibitors…"). Each copy
    is indexed separately, so one query can fill several top-k slots with the
    same sentence. Distinct from cross-document repetition, which is *not*
    redundant: NG28 and NG17 make the same recommendation for different
    populations, and both must stay retrievable.
    """
    by_doc: dict[str, Counter] = {}
    for chunk in chunks:
        for para in re.split(r"\n\s*\n", chunk["text"]):
            para = " ".join(para.split())
            if len(para) >= min_chars:
                by_doc.setdefault(chunk["doc_id"], Counter())[para] += 1

    blocks = []
    for doc_id, counter in by_doc.items():
        for para, count in counter.items():
            if count >= min_repeats:
                blocks.append({"doc_id": doc_id, "repeats": count,
                               "chars": len(para), "text": para[:160]})
    return sorted(blocks, key=lambda b: -b["repeats"])


def cross_document_overlap(chunks: list[dict], pairs: list[dict]) -> dict:
    """How much near-duplicate content each document pair shares."""
    counts: Counter = Counter()
    for pair in pairs:
        if not pair["same_document"]:
            counts[tuple(sorted((pair["a_ref"], pair["b_ref"])))] += 1
    return {f"{a} ↔ {b}": n for (a, b), n in counts.most_common()}


def run(index_dir: Path, pdf_dir: Path, threshold: float = 0.95,
        parse_pdfs: bool = True) -> dict:
    chunks, vectors = load_index(index_dir)
    manifest = json.loads((pdf_dir / "manifest.json").read_text(encoding="utf-8"))
    indexed = {c["doc_id"] for c in chunks}
    manifest = [m for m in manifest if m["doc_id"] in indexed]

    audits = audit_documents(chunks, manifest, parse_pdfs)
    pairs = find_near_duplicates(chunks, vectors, threshold) if vectors is not None else []
    for pair in pairs:
        if pair["same_document"]:
            doc_id = next(c["doc_id"] for c in chunks if c["chunk_id"] == pair["a"])
            audits[doc_id].near_dupes_within += 1

    return {
        "index": {"chunks": len(chunks), "documents": len(audits)},
        "documents": {k: vars(v) for k, v in audits.items()},
        "repeated_blocks": repeated_blocks(chunks),
        "near_duplicates": {
            "threshold": threshold,
            "total_pairs": len(pairs),
            "within_document": sum(1 for p in pairs if p["same_document"]),
            "cross_document": sum(1 for p in pairs if not p["same_document"]),
            "document_pair_counts": cross_document_overlap(chunks, pairs),
            "examples": pairs[:25],
        },
    }


def main(argv: list[str] | None = None) -> int:
    from config import SETTINGS

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--near-dup-threshold", type=float, default=0.95)
    parser.add_argument("--no-parse", action="store_true",
                        help="skip re-parsing the PDFs (faster)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    configure_console()

    report = run(SETTINGS.paths.index_dir, SETTINGS.paths.pdf_dir,
                 args.near_dup_threshold, not args.no_parse)

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    print(f"Corpus: {report['index']['chunks']} chunks / "
          f"{report['index']['documents']} documents\n")
    header = (f"{'doc':<8}{'pages':>6}{'secs':>6}{'chunks':>7}{'chars':>9}"
              f"{'mean':>6}{'short':>6}{'lowval':>7}{'broken':>7}{'dupes':>6}{'nearD':>6}")
    print(header)
    print("-" * len(header))
    for audit in report["documents"].values():
        print(f"{audit['ref']:<8}{audit['pages']:>6}{audit['sections']:>6}"
              f"{audit['chunks']:>7}{audit['chars']:>9}{audit['chars_mean']:>6}"
              f"{audit['short_chunks']:>6}{audit['low_value_chunks']:>7}"
              f"{audit['broken_text_chunks']:>7}{audit['exact_dupes_within']:>6}"
              f"{audit['near_dupes_within']:>6}")

    nd = report["near_duplicates"]
    print(f"\nNear-duplicate pairs at cosine >= {nd['threshold']}: {nd['total_pairs']} "
          f"({nd['within_document']} within, {nd['cross_document']} across documents)")
    if nd["document_pair_counts"]:
        print("  cross-document overlap:")
        for pair, count in nd["document_pair_counts"].items():
            print(f"    {pair:<20} {count}")
    if nd["examples"]:
        print("\n  worst offenders:")
        for pair in nd["examples"][:8]:
            scope = "same doc" if pair["same_document"] else "cross-doc"
            print(f"    {pair['score']:.3f} ({scope}, jaccard {pair['lexical_jaccard']}) "
                  f"{pair['a_ref']} {pair['a_section'][:30]!r} ~ "
                  f"{pair['b_ref']} {pair['b_section'][:30]!r}")

    blocks = report["repeated_blocks"]
    print(f"\nRepeated boilerplate paragraphs (>=3 copies in one document): {len(blocks)}")
    for block in blocks[:6]:
        print(f"    x{block['repeats']:<3} {block['doc_id']:<11} "
              f"{block['chars']:>4} chars  {block['text'][:70]!r}")
    wasted = sum((b["repeats"] - 1) * b["chars"] for b in blocks)
    print(f"    redundant characters if deduplicated: {wasted:,}")

    total_missing = sum(a["missing_metadata"] for a in report["documents"].values())
    print(f"\nchunks with incomplete metadata: {total_missing}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
