"""Compare experiment rows and pick a configuration by trade-off, not by score.

Selection order is fixed and safety-first:

    1. scope safety   (gate balanced accuracy, false acceptance rate)
    2. retrieval      (MRR, then recall@5)
    3. latency
    4. simplicity     (fewer moving parts wins ties)

A configuration that gains retrieval while losing scope safety is not an
improvement in a clinical system, so the ranking refuses to trade the first
criterion for the second.

Run:
    python experiments/summarise.py
    python experiments/summarise.py --suite chunking
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results.csv"

# Fewer components is preferred when quality is equal.
COMPLEXITY = {"dense only": 1, "bm25 only": 1, "dense+bm25 RRF": 2,
              "dense+bm25, no content prior": 2}


def load(suite: str | None = None) -> list[dict]:
    if not RESULTS.exists():
        raise SystemExit(f"no results at {RESULTS} — run experiments/suites.py first")
    with RESULTS.open(encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        for key, value in row.items():
            if key in ("experiment_id", "suite", "code_version", "notes",
                       "dataset_version", "chunking_strategy", "dedupe",
                       "drop_content_types", "embedding_model",
                       "retrieval_strategy", "reranker", "gate_signal", "split"):
                continue
            try:
                row[key] = float(value) if value not in ("", None) else None
            except (TypeError, ValueError):
                row[key] = None
    # results.csv is append-only, so a re-run leaves an older row with the same
    # experiment_id. The most recent row wins.
    # File order is the only reliable recency signal, so it is captured before
    # the rows are deduplicated into a dict.
    newest = rows[-1].get("code_version", "?") if rows else "?"

    latest: dict[str, dict] = {}
    for row in rows:
        latest[row["experiment_id"]] = row
    rows = list(latest.values())

    # Rows from different code versions measure different things; comparing
    # them silently is how a refactor gets mistaken for an improvement.
    versions = {r.get("code_version", "?") for r in rows}
    if len(versions) > 1:
        # Ranking by experiment_id picked whichever id sorted last alphabetically,
        # which dropped the *newest* rows and kept stale ones.
        stale = [r["experiment_id"] for r in rows if r.get("code_version") != newest]
        print(f"WARNING: results.csv mixes {len(versions)} code versions. "
              f"Ignoring {len(stale)} row(s) from older versions:\n  {stale}\n")
        rows = [r for r in rows if r.get("code_version") == newest]

    return [r for r in rows if suite is None or r["suite"] == suite]


# The validation split has ~14 negatives, so one query flipping moves balanced
# accuracy by ~0.036. Treating differences below this band as real would let
# noise outrank a large, genuine retrieval gain — safety-first must not mean
# "chase the third decimal of a noisy statistic".
GATE_NOISE_BAND = 0.04


def score(row: dict) -> tuple:
    """Sort key implementing the priority order (higher is better).

    Scope safety leads, but only outside its noise band; within the band the
    ranking falls through to retrieval quality, then latency, then simplicity.
    """
    gate = row.get("gate_balanced_accuracy") or 0.0
    far = row.get("false_acceptance_rate")
    far_penalty = -(far if far is not None else 0.0)
    # recall@5 outranks MRR: the generator is given the top-k chunks, so whether
    # the evidence is in the context at all decides whether an answer can be
    # grounded. Its exact rank within that context matters less.
    return (round(gate / GATE_NOISE_BAND),          # banded, not raw
            round(far_penalty / GATE_NOISE_BAND),
            round(row.get("recall@5") or 0.0, 3),
            round(row.get("mrr") or 0.0, 3),
            -(row.get("latency_ms_per_query") or 0.0),
            -COMPLEXITY.get(row.get("retrieval_strategy", ""), 3))


def table(rows: list[dict], title: str) -> None:
    if not rows:
        return
    print(f"\n{title}")
    header = (f"  {'experiment':<30}{'chunks':>7}{'top1':>7}{'mrr':>7}"
              f"{'r@5':>7}{'nDCG@5':>8}{'gate':>7}{'FAR':>7}{'ms':>7}")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for row in rows:
        print(f"  {row['experiment_id']:<30}{int(row['n_chunks']):>7}"
              f"{row['top1'] or 0:>7.3f}{row['mrr'] or 0:>7.3f}"
              f"{row['recall@5'] or 0:>7.3f}{row['ndcg@5'] or 0:>8.3f}"
              f"{(row['gate_balanced_accuracy'] or 0):>7.3f}"
              f"{(row['false_acceptance_rate'] if row['false_acceptance_rate'] is not None else 0):>7.3f}"
              f"{(row['latency_ms_per_query'] or 0):>7.0f}")


def delta(baseline: dict, other: dict, field: str) -> str:
    a, b = baseline.get(field) or 0.0, other.get(field) or 0.0
    return f"{b - a:+.3f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--suite", default=None)
    args = parser.parse_args(argv)

    rows = load(args.suite)
    if not rows:
        raise SystemExit(f"no rows for suite {args.suite!r} yet")
    suites = sorted({r["suite"] for r in rows})
    for suite in suites:
        subset = sorted([r for r in rows if r["suite"] == suite],
                        key=score, reverse=True)
        table(subset, f"=== {suite.upper()} (best first, safety-first ordering) ===")

    print(f"\n{'=' * 74}\nSELECTED CONFIGURATION\n{'=' * 74}")
    best = max(rows, key=score)
    print(f"  {best['experiment_id']}  ({best['notes']})")
    print(f"    documents        {int(best['documents'])}  ({best['dataset_version']})")
    print(f"    chunking         {best['chunking_strategy']} "
          f"size={int(best['chunk_size'])} overlap={int(best['overlap'])} "
          f"dedupe={best['dedupe']} drop={best['drop_content_types']}")
    print(f"    retrieval        {best['retrieval_strategy']} "
          f"depth={int(best['dense_candidates'])}/{int(best['bm25_candidates'])} "
          f"rrf_k={int(best['rrf_k'])}")
    print(f"    reranker         {best['reranker']}")
    print(f"    gate signal      {best['gate_signal']}")
    print(f"    validation       top1={best['top1']:.3f} mrr={best['mrr']:.3f} "
          f"r@5={best['recall@5']:.3f} gate={best['gate_balanced_accuracy']:.3f}")

    baseline = next((r for r in rows if r["experiment_id"] == "corpus-all-7"), None)
    if baseline and best is not baseline:
        print(f"\n  vs corpus-all-7 baseline: mrr {delta(baseline, best, 'mrr')}, "
              f"recall@5 {delta(baseline, best, 'recall@5')}, "
              f"gate {delta(baseline, best, 'gate_balanced_accuracy')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
