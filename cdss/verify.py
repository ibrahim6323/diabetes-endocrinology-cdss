"""Day 1 acceptance check for the ingested corpus.

Answers the three questions Day 1 has to answer before Day 2 starts:

  1. Is the corpus complete?  — how much of each PDF's body text reached a chunk.
  2. Are the citations true?  — re-open the cited page in the PDF and confirm the
     chunk's opening text is really on it.
  3. Is the index sane?      — size distribution, duplicates, empty chunks.

  python -m ingest.verify
  python -m ingest.verify --sample 0        # check every chunk, not a sample
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

from pypdf import PdfReader

from .parse import parse_pdf

WS_RE = re.compile(r"\s+")


def _norm(text: str) -> str:
    return WS_RE.sub(" ", text.replace("’", "'").replace("‘", "'")).strip().lower()


def check_citations(chunks: list[dict], manifest: list[dict], sample: int,
                    probe_chars: int = 45) -> dict:
    by_doc: dict[str, list[dict]] = {}
    for c in chunks:
        by_doc.setdefault(c["doc_id"], []).append(c)

    results = {"checked": 0, "page_exact": 0, "page_in_range": 0, "misses": []}
    for entry in manifest:
        doc_id = entry["doc_id"]
        doc_chunks = by_doc.get(doc_id, [])
        if not doc_chunks:
            continue
        picked = doc_chunks if not sample else random.sample(
            doc_chunks, min(sample, len(doc_chunks)))
        reader = PdfReader(entry["local_path"])
        page_cache: dict[int, str] = {}

        def page_text(n: int) -> str:
            if n not in page_cache:
                page_cache[n] = _norm(reader.pages[n - 1].extract_text() or "")
            return page_cache[n]

        for chunk in picked:
            body = _norm(chunk["text"])
            if len(body) < 40:
                continue
            # Two probes: the opening, and one from the middle. A chunk that
            # straddles a page break has an opening that exists on no single
            # page, so the middle probe is what confirms the range.
            probes = [body[:probe_chars]]
            mid = len(body) // 2
            probes.append(body[mid:mid + probe_chars])
            results["checked"] += 1
            start, end = chunk["page_start"], chunk["page_end"]
            if any(p in page_text(start) for p in probes):
                results["page_exact"] += 1
                results["page_in_range"] += 1
                continue
            span = range(max(1, start - 1), min(len(reader.pages), end + 1) + 1)
            if any(p in page_text(pg) for p in probes for pg in span):
                results["page_in_range"] += 1
            else:
                results["misses"].append({"chunk_id": chunk["chunk_id"],
                                          "citation": chunk["citation"],
                                          "probe": probes[0][:60]})
    return results


def _union_length(spans: list[tuple[int, int]]) -> int:
    total, cur_start, cur_end = 0, None, None
    for start, end in sorted(spans):
        if cur_end is None or start > cur_end:
            total += (cur_end - cur_start) if cur_end is not None else 0
            cur_start, cur_end = start, end
        else:
            cur_end = max(cur_end, end)
    if cur_end is not None:
        total += cur_end - cur_start
    return total


def coverage(manifest: list[dict], chunks: list[dict]) -> dict:
    """Body-text coverage measured on unique character ranges, so the overlap
    between neighbouring chunks is not double-counted."""
    out = {}
    for entry in manifest:
        parsed = parse_pdf(Path(entry["local_path"]), entry["doc_id"])
        body = sum(len(s.text) for s in parsed.sections if not s.is_front_matter)
        front = [s.title for s in parsed.sections if s.is_front_matter]
        mine = [c for c in chunks if c["doc_id"] == entry["doc_id"]]
        unique = _union_length([(c["char_start"], c["char_end"]) for c in mine])
        out[entry["doc_id"]] = {
            "pages": parsed.n_pages,
            "sections": len(parsed.sections),
            "body_chars": body,
            "chunk_chars": sum(c["n_chars"] for c in mine),
            "unique_chars": unique,
            "coverage_pct": round(100 * unique / body, 1) if body else 0.0,
            "front_matter_sections": len(front),
            "front_matter_titles": front[:12],
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default="index")
    ap.add_argument("--pdf-dir", default="data/pdfs")
    ap.add_argument("--sample", type=int, default=60,
                    help="chunks per document to citation-check (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)

    index = Path(args.index)
    chunks = [json.loads(l) for l in
              (index / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if l]
    manifest = json.loads((Path(args.pdf_dir) / "manifest.json").read_text(encoding="utf-8"))
    # The manifest catalogues every PDF ever fetched; verify only what this
    # index actually contains.
    indexed = {c["doc_id"] for c in chunks}
    manifest = [m for m in manifest if m["doc_id"] in indexed]
    missing = indexed - {m["doc_id"] for m in manifest}
    if missing:
        raise SystemExit(f"indexed documents missing from the PDF manifest: {sorted(missing)}")

    print(f"chunks: {len(chunks)}")

    sizes = sorted(c["n_chars"] for c in chunks)
    print("\n== size distribution ==")
    for label, value in [("min", sizes[0]), ("p25", sizes[len(sizes) // 4]),
                         ("median", sizes[len(sizes) // 2]),
                         ("p75", sizes[3 * len(sizes) // 4]), ("max", sizes[-1])]:
        print(f"  {label:6s} {value}")
    empty = [c["chunk_id"] for c in chunks if not c["text"].strip()]
    seen: dict[str, str] = {}
    dupes = []
    for c in chunks:
        key = _norm(c["text"])
        if key in seen:
            dupes.append((seen[key], c["chunk_id"]))
        seen[key] = c["chunk_id"]
    print(f"  empty: {len(empty)}   exact duplicates: {len(dupes)}")

    print("\n== coverage ==")
    for doc_id, info in coverage(manifest, chunks).items():
        print(f"  {doc_id}: {info['coverage_pct']}% of body text "
              f"({info['unique_chars']:,} unique of {info['body_chars']:,} chars; "
              f"{info['chunk_chars']:,} incl. overlap), "
              f"{info['pages']} pages, {info['front_matter_sections']} front-matter sections")
        print(f"     dropped: {', '.join(info['front_matter_titles'])}")

    print("\n== citation accuracy ==")
    res = check_citations(chunks, manifest, args.sample)
    n = max(res["checked"], 1)
    print(f"  checked {res['checked']} chunks")
    print(f"  text found on the exact cited page : {res['page_exact']} "
          f"({100 * res['page_exact'] / n:.1f}%)")
    print(f"  text found within cited page range : {res['page_in_range']} "
          f"({100 * res['page_in_range'] / n:.1f}%)")
    for miss in res["misses"][:8]:
        print(f"   MISS {miss['chunk_id']}  {miss['citation']}\n        {miss['probe']}")

    (index / "verify_report.json").write_text(json.dumps({
        "n_chunks": len(chunks),
        "size": {"min": sizes[0], "median": sizes[len(sizes) // 2], "max": sizes[-1]},
        "empty": len(empty), "duplicates": len(dupes),
        "coverage": coverage(manifest, chunks),
        "citation_check": res,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nreport -> {index / 'verify_report.json'}")


if __name__ == "__main__":
    main()
