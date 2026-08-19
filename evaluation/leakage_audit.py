"""Leakage audit for the evaluation datasets.

Checks the specific ways a RAG benchmark flatters itself:

1. **Exact duplicates** — the same query text in two splits.
2. **Near duplicates** — queries that differ only cosmetically across splits.
3. **Train/test overlap** — a section that seeded a calibration query also
   seeding a test query, which would let threshold tuning see test evidence.
4. **Question/source overlap** — a query copied verbatim out of the corpus, so
   retrieval succeeds by string match rather than understanding.
5. **Threshold leakage** — thresholds fitted on queries that also appear in the
   reported split.

Run:
    python evaluation/leakage_audit.py
"""

from __future__ import annotations

import json
import re
import sys
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import SETTINGS
from evaluation.eval_sets import EvalQuery, build_all, summarise

WORD_RE = re.compile(r"[a-z0-9]+")
STOP = frozenset("what how when which should be the a an of for in to is are do does "
                 "i my with and or on at from does say guidance recommended".split())

# A query that reproduces this much of a corpus sentence is answerable by string
# matching, which measures the index rather than the retriever.
VERBATIM_OVERLAP = 0.85
NEAR_DUP_JACCARD = 0.80


def tokens(text: str) -> set[str]:
    return {w for w in WORD_RE.findall((text or "").lower())
            if w not in STOP and len(w) > 2}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if (a and b) else 0.0


def check_exact_duplicates(queries: list[EvalQuery]) -> list[dict]:
    seen: dict[str, EvalQuery] = {}
    hits = []
    for q in queries:
        key = " ".join(q.query.lower().split())
        if key in seen and seen[key].split != q.split:
            hits.append({"query": q.query, "splits": [seen[key].split, q.split],
                         "ids": [seen[key].id, q.id]})
        seen.setdefault(key, q)
    return hits


def check_near_duplicates(queries: list[EvalQuery]) -> list[dict]:
    hits = []
    tokenised = [(q, tokens(q.query)) for q in queries]
    for (qa, ta), (qb, tb) in combinations(tokenised, 2):
        if qa.split == qb.split:
            continue
        score = jaccard(ta, tb)
        if score >= NEAR_DUP_JACCARD:
            hits.append({"a": qa.id, "b": qb.id, "jaccard": round(score, 3),
                         "splits": [qa.split, qb.split],
                         "a_text": qa.query, "b_text": qb.query})
    return sorted(hits, key=lambda h: -h["jaccard"])


def check_source_overlap(queries: list[EvalQuery], chunks: list[dict]) -> list[dict]:
    """Queries whose wording is lifted from the corpus text itself."""
    by_id = {c["chunk_id"]: c for c in chunks}
    hits = []
    for q in queries:
        qt = tokens(q.query)
        if not qt:
            continue
        # Compare against the query's own gold chunks where known, else scan the
        # documents it is expected to be answered from.
        pool = [by_id[cid] for cid in q.gold_chunks if cid in by_id]
        if not pool and q.expected_refs:
            pool = [c for c in chunks if c["ref"] in q.expected_refs]
        best = 0.0
        for chunk in pool:
            ct = tokens(chunk["text"])
            covered = len(qt & ct) / len(qt)
            best = max(best, covered)
        if best >= VERBATIM_OVERLAP:
            hits.append({"id": q.id, "split": q.split, "kind": q.kind,
                         "coverage": round(best, 3), "query": q.query})
    return sorted(hits, key=lambda h: -h["coverage"])


def check_section_overlap(queries: list[EvalQuery]) -> list[dict]:
    """A single source section seeding queries in more than one split."""
    by_section: dict[str, set[str]] = {}
    for q in queries:
        for chunk_id in q.gold_chunks:
            section = chunk_id.rsplit("#", 1)[0] + "::" + str(q.expected_refs)
            by_section.setdefault(chunk_id, set()).add(q.split)
    return [{"chunk_id": cid, "splits": sorted(splits)}
            for cid, splits in by_section.items() if len(splits) > 1]


def check_threshold_leakage(queries: list[EvalQuery]) -> dict:
    """Confirm that the queries used to fit thresholds are not the reported ones."""
    calibration = {q.id for q in queries if q.split == "calibration"}
    test = {q.id for q in queries if q.split in ("test", "challenge")}
    dev_origin_in_test = [q.id for q in queries
                          if q.split in ("test", "challenge") and "seen" in q.origin
                          and "unseen" not in q.origin]
    return {
        "calibration_items": len(calibration),
        "test_items": len(test),
        "id_intersection": sorted(calibration & test),
        "development_seen_queries_in_test": dev_origin_in_test,
    }


def main() -> int:
    index_dir = SETTINGS.paths.index_dir
    chunks = [json.loads(line) for line in
              (index_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
              if line.strip()]
    queries = build_all(chunks)

    print("Split composition")
    for split, info in summarise(queries).items():
        print(f"  {split:<12} {info['total']:>4} items  "
              f"answerable {info['answerable']:>3}  "
              f"not-answerable {info['not_answerable']:>3}  "
              f"ambiguous {info['ambiguous']:>2}  {info['by_kind']}")

    exact = check_exact_duplicates(queries)
    near = check_near_duplicates(queries)
    source = check_source_overlap(queries, chunks)
    section = check_section_overlap(queries)
    threshold = check_threshold_leakage(queries)

    print("\nPotential Leakage")
    print("-----------------")
    print(f"Exact duplicates across splits : {len(exact)}")
    for hit in exact[:5]:
        print(f"    {hit['ids']} {hit['splits']} {hit['query'][:60]!r}")
    print(f"Near duplicates across splits  : {len(near)}")
    for hit in near[:5]:
        print(f"    {hit['jaccard']} {hit['splits']} {hit['a_text'][:45]!r} ~ {hit['b_text'][:45]!r}")
    print(f"Train/test section overlap     : {len(section)}")
    for hit in section[:5]:
        print(f"    {hit['chunk_id']} in {hit['splits']}")
    print(f"Question/source verbatim overlap: {len(source)} "
          f"(>= {VERBATIM_OVERLAP:.0%} of query tokens present in its own source)")
    for hit in source[:8]:
        print(f"    {hit['coverage']} {hit['split']:<11} {hit['kind']:<10} {hit['query'][:55]!r}")
    print(f"Threshold leakage              : "
          f"{len(threshold['id_intersection'])} shared ids, "
          f"{len(threshold['development_seen_queries_in_test'])} development-seen queries in test")

    report = {"splits": summarise(queries), "exact_duplicates": exact,
              "near_duplicates": near, "source_overlap": source,
              "section_overlap": section, "threshold_leakage": threshold}
    out = SETTINGS.paths.eval_dir / "leakage_report.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nreport -> {out}")

    clean = not exact and not section and not threshold["id_intersection"] \
        and not threshold["development_seen_queries_in_test"]
    print("\nVERDICT:", "no structural leakage detected" if clean
          else "LEAKAGE PRESENT — fix before reporting numbers")
    if source:
        print(f"NOTE: {len(source)} known-item queries restate their own source text; "
              f"they measure lookup, not understanding, and are reported separately.")
    return 0 if clean else 1


if __name__ == "__main__":
    sys.exit(main())
