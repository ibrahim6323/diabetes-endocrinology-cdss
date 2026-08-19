"""Retrieval quality as a function of k, measured at a depth that supports it.

`run_eval.py` retrieves the production top-k (5), so its recall@10 is identical
to its recall@5 by construction — the list simply has no tenth item. This script
retrieves deeper so every reported k is real, and shows what the extra depth buys.

Reported separately for the two query kinds, because auto-generated known-item
queries restate their own section heading and flatter lexical matching, while
the hand-written clinical questions are paraphrased.

Run:
    python evaluation/retrieval_curve.py
    python evaluation/retrieval_curve.py --split validation --depth 20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cdss.logging_utils import configure_logging
from config import SETTINGS
from day2_retrieval import HybridRetriever
from evaluation.eval_sets import build_all, get_split
from evaluation.metrics import (bootstrap_ci, ndcg_at_k, precision_at_k,
                                recall_at_k, reciprocal_rank)
from experiments.runner import keyword_gold

K_VALUES = (1, 3, 5, 10)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="test",
                        choices=["test", "validation", "calibration", "challenge"])
    parser.add_argument("--depth", type=int, default=10,
                        help="chunks retrieved per query; must be >= max k")
    args = parser.parse_args(argv)

    configure_logging(SETTINGS.paths.log_dir, "ERROR")
    chunks = [json.loads(line) for line in
              (SETTINGS.paths.index_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
              if line.strip()]
    retriever = HybridRetriever(SETTINGS)

    queries = [q for q in get_split(build_all(chunks), args.split)
               if q.answerable is True]

    rows: list[dict] = []
    for query in queries:
        gold = query.resolve_gold(chunks) or keyword_gold(query, chunks)
        if not gold:
            continue
        result = retriever.retrieve(query.query, top_k=args.depth)
        retrieved = [c.chunk_id for c in result.chunks]
        entry = {"kind": query.kind, "n_gold": len(gold),
                 "mrr": reciprocal_rank(retrieved, gold),
                 "hit@1": 1.0 if retrieved and retrieved[0] in gold else 0.0}
        for k in K_VALUES:
            entry[f"recall@{k}"] = recall_at_k(retrieved, gold, k)
            entry[f"precision@{k}"] = precision_at_k(retrieved, gold, k)
            entry[f"ndcg@{k}"] = ndcg_at_k(retrieved, gold, k)
            entry[f"hit@{k}"] = 1.0 if set(retrieved[:k]) & gold else 0.0
        rows.append(entry)

    def table(subset: list[dict], title: str) -> None:
        if not subset:
            return
        print(f"\n{title}  (n={len(subset)})")
        print(f"  {'k':>3}  {'hit rate':>20}  {'recall@k':>20}  "
              f"{'precision@k':>20}  {'nDCG@k':>8}")
        print("  " + "-" * 78)
        for k in K_VALUES:
            hit = bootstrap_ci([r[f"hit@{k}"] for r in subset])
            rec = bootstrap_ci([r[f"recall@{k}"] for r in subset])
            pre = bootstrap_ci([r[f"precision@{k}"] for r in subset])
            ndcg = bootstrap_ci([r[f"ndcg@{k}"] for r in subset])
            print(f"  {k:>3}  {hit['mean']:.3f} [{hit['lo']:.2f},{hit['hi']:.2f}]  "
                  f"{rec['mean']:.3f} [{rec['lo']:.2f},{rec['hi']:.2f}]  "
                  f"{pre['mean']:.3f} [{pre['lo']:.2f},{pre['hi']:.2f}]  "
                  f"{ndcg['mean']:>8.3f}")
        mrr = bootstrap_ci([r["mrr"] for r in subset])
        gold = bootstrap_ci([float(r["n_gold"]) for r in subset])
        share = gold["mean"] / len(chunks)
        print(f"  MRR {mrr['mean']:.3f} [{mrr['lo']:.2f},{mrr['hi']:.2f}]"
              f"   ·  mean gold chunks per query {gold['mean']:.1f}"
              f" ({share:.1%} of the index)")
        # A gold set covering a large slice of the index makes recall tiny and
        # hit rate near-certain, whatever the retriever does. Say so rather than
        # report a 1.000 that means nothing.
        if share > 0.02:
            print("  NOTE: the gold set is too large for recall@k or hit rate to be"
                  " meaningful here —")
            print("        these labels mark every chunk in the expected document"
                  " containing a keyword.")
            print("        Rank-based numbers (MRR, precision@1) remain informative.")

    print(f"Split: {args.split}   retrieval depth: {args.depth}   "
          f"index: {len(chunks)} chunks")
    print("hit rate = at least one gold chunk in the top k "
          "(what decides whether an answer can be grounded)")
    table(rows, "ALL LABELLED QUERIES")
    table([r for r in rows if r["kind"] == "clinical"],
          "CLINICAL — paraphrased questions (the honest measure)")
    table([r for r in rows if r["kind"] == "known_item"],
          "KNOWN-ITEM — restate their own heading (flatters lexical matching)")

    out = SETTINGS.paths.eval_dir / f"retrieval_curve_{args.split}.json"
    out.write_text(json.dumps({"split": args.split, "depth": args.depth,
                               "n_queries": len(rows), "per_query": rows},
                              indent=2), encoding="utf-8")
    print(f"\nreport -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
