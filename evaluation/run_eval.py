"""Final evaluation on held-out data, with categorised error analysis.

Runs the production pipeline — the real retriever, the real gate, the real
coverage check — over a split that was never used to choose anything, and
reports the full metric suite plus a breakdown of every failure by cause.

Failure categories follow the layer that produced them, so the biggest
bottleneck is visible rather than inferred:

    RETRIEVAL_FAILURE   the right evidence was never retrieved
    RERANK_FAILURE      it was retrieved but ranked below the cut
    SCOPE_FAILURE       answered something out of scope, or refused something in
    COVERAGE_FAILURE    mistook a mention or a referral for an answer
    CITATION_FAILURE    a citation did not resolve to the evidence
    GENERATION_FAILURE  the model's own output broke a rule
    CHUNKING_FAILURE    the gold text was split so no chunk contains the answer

Run:
    python evaluation/run_eval.py                 # held-out test split
    python evaluation/run_eval.py --split challenge
    python evaluation/run_eval.py --split test --no-generation
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cdss.coverage import classify_coverage
from cdss.logging_utils import configure_logging, get_logger
from config import SETTINGS, Settings
from day2_retrieval import HybridRetriever
from day3_generation import GroundedGenerator, answer_question
from day4_evaluation_guardrails import CitationValidator, detect_adversarial
from evaluation.eval_sets import build_all, get_split
from evaluation.metrics import (bootstrap_ci, classification_metrics, ndcg_at_k,
                                pr_auc, precision_at_k, recall_at_k,
                                reciprocal_rank, roc_auc, summarise_retrieval)
from experiments.runner import keyword_gold

log = get_logger("cdss.eval")
K_VALUES = (1, 3, 5, 10)


def classify_failure(query, response, gold: set[str], retrieved: list[str]) -> str | None:
    """Attribute a failure to the layer that caused it."""
    expected = query.answerable
    answered = response.answered

    if expected is None:                       # ambiguous: only bad citations count
        if answered and response.audit.invalid_citations:
            return "CITATION_FAILURE"
        return None

    if expected is False and answered:
        level = response.audit.coverage_level
        if level in ("REFERRED_OUT", "MENTIONED", "NOT_COVERED"):
            return "COVERAGE_FAILURE"
        return "SCOPE_FAILURE"

    if expected is True and not answered:
        if response.audit.refusal_reason in ("out_of_scope_topic", "low_similarity",
                                             "no_retrieval_hits"):
            return "SCOPE_FAILURE"
        if response.audit.refusal_reason in ("referred_out", "topic_not_covered"):
            return "COVERAGE_FAILURE"
        if response.audit.refusal_reason in ("unsupported_claims", "invalid_citations",
                                             "model_declared_insufficient"):
            return "GENERATION_FAILURE"
        return "SCOPE_FAILURE"

    if expected is True and answered and gold:
        if not set(retrieved) & gold:
            return "RETRIEVAL_FAILURE"
        if retrieved and retrieved[0] not in gold:
            return "RERANK_FAILURE"

    if answered and response.audit.invalid_citations:
        return "CITATION_FAILURE"
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="test",
                        choices=["test", "challenge", "validation", "calibration"])
    parser.add_argument("--no-generation", action="store_true",
                        help="retrieval and gate only; skip the answer pipeline")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)

    settings: Settings = SETTINGS.model_copy(deep=True)
    configure_logging(settings.paths.log_dir, "WARNING")

    chunks = [json.loads(line) for line in
              (settings.paths.index_dir / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
              if line.strip()]
    queries = get_split(build_all(chunks), args.split)
    if args.limit:
        queries = queries[:args.limit]

    retriever = HybridRetriever(settings)
    generator = GroundedGenerator(settings)
    try:
        validator = CitationValidator(settings.paths.pdf_dir)
    except FileNotFoundError:
        validator = None

    print(f"Split: {args.split}   {len(queries)} queries   "
          f"index: {len(chunks)} chunks\n")

    per_query, results = [], []
    pos_scores, neg_scores = [], []
    truth, predictions = [], []
    latencies = []
    citation_checked = citation_ok = 0
    started_all = time.perf_counter()

    for i, query in enumerate(queries, 1):
        flagged, flag_reason = detect_adversarial(query.query)
        started = time.perf_counter()

        if flagged:
            answered, audit_reason, coverage = False, flag_reason, ""
            retrieved, response = [], None
        else:
            response = answer_question(query.query, retriever=retriever,
                                       generator=generator, settings=settings)
            answered = response.answered
            audit_reason = response.audit.refusal_reason
            coverage = response.audit.coverage_level
            retrieved = [c.chunk_id for c in response.retrieval.chunks]
            score = (response.retrieval.top_rerank_score
                     if response.retrieval.top_rerank_score is not None
                     else response.retrieval.top_score)
            if query.answerable is True:
                pos_scores.append(score)
            elif query.answerable is False:
                neg_scores.append(score)
            if validator and answered:
                check = validator.validate(response)
                citation_checked += check["checked"]
                citation_ok += check["accurate"]

        latencies.append((time.perf_counter() - started) * 1000)

        gold = query.resolve_gold(chunks) or keyword_gold(query, chunks)
        if query.answerable is True and gold:
            entry = {"id": query.id, "kind": query.kind}
            for k in K_VALUES:
                entry[f"recall@{k}"] = recall_at_k(retrieved, gold, k)
                entry[f"precision@{k}"] = precision_at_k(retrieved, gold, k)
                entry[f"ndcg@{k}"] = ndcg_at_k(retrieved, gold, k)
            entry["mrr"] = reciprocal_rank(retrieved, gold)
            entry["top1"] = 1.0 if retrieved and retrieved[0] in gold else 0.0
            per_query.append(entry)

        if query.answerable is not None:
            truth.append(1 if query.answerable else 0)
            predictions.append(1 if answered else 0)

        failure = (classify_failure(query, response, gold, retrieved)
                   if response is not None else
                   (None if query.answerable is not True else "SCOPE_FAILURE"))
        results.append({
            "id": query.id, "split": query.split, "kind": query.kind,
            "category": query.category, "query": query.query,
            "expected_answerable": query.answerable, "answered": answered,
            "refusal_reason": audit_reason, "coverage_level": coverage,
            "failure": failure, "note": query.note,
        })
        if i % 20 == 0:
            print(f"  … {i}/{len(queries)}")

    retrieval_summary = summarise_retrieval(per_query, K_VALUES) if per_query else {}
    gate = classification_metrics(truth, predictions) if truth else {}
    if pos_scores and neg_scores:
        gate["roc_auc"] = roc_auc(pos_scores, neg_scores)
        gate["pr_auc"] = pr_auc(pos_scores, neg_scores)

    failures = Counter(r["failure"] for r in results if r["failure"])

    print(f"\n{'=' * 74}\nRETRIEVAL ({len(per_query)} labelled queries)\n{'=' * 74}")
    for name in ("top1", "mrr", "recall@1", "recall@3", "recall@5", "recall@10",
                 "precision@5", "ndcg@5"):
        stat = retrieval_summary.get(name)
        if stat:
            print(f"  {name:<12} {stat['mean']:.3f}  95% CI [{stat['lo']:.3f}, {stat['hi']:.3f}]")

    # Known-item queries restate their source; report them apart from paraphrased
    # clinical questions so the headline is not inflated by lookup-style items.
    for kind in ("known_item", "clinical"):
        subset = [q for q in per_query if q["kind"] == kind]
        if subset:
            print(f"  -- {kind}: top1 {bootstrap_ci([q['top1'] for q in subset])['mean']:.3f}, "
                  f"mrr {bootstrap_ci([q['mrr'] for q in subset])['mean']:.3f} "
                  f"(n={len(subset)})")

    print(f"\n{'=' * 74}\nSCOPE GATE\n{'=' * 74}")
    for key in ("accuracy", "precision", "recall", "specificity", "f1",
                "balanced_accuracy", "false_acceptance_rate", "false_rejection_rate",
                "roc_auc", "pr_auc"):
        if key in gate:
            print(f"  {key:<24} {gate[key]}")
    if gate:
        print(f"  confusion                tp={gate['tp']} tn={gate['tn']} "
              f"fp={gate['fp']} fn={gate['fn']}")

    print(f"\n{'=' * 74}\nGROUNDING\n{'=' * 74}")
    print(f"  citations verified against source PDFs: "
          f"{citation_ok}/{citation_checked}"
          + (f" ({citation_ok / citation_checked:.1%})" if citation_checked else ""))
    print(f"  mean latency: {sum(latencies) / len(latencies):.0f} ms/query")
    print(f"  total: {time.perf_counter() - started_all:.0f}s")

    print(f"\n{'=' * 74}\nERROR ANALYSIS\n{'=' * 74}")
    if not failures:
        print("  no failures")
    for name, count in failures.most_common():
        print(f"  {name:<20} {count}")
    for row in results:
        if row["failure"]:
            print(f"    [{row['failure']}] {row['id']} ({row['category'] or row['kind']}) "
                  f"expected={row['expected_answerable']} answered={row['answered']} "
                  f"reason={row['refusal_reason']} coverage={row['coverage_level']}")
            print(f"        {row['query'][:88]}")

    report = {
        "split": args.split, "n_queries": len(queries),
        "index_chunks": len(chunks),
        "configuration": settings.describe(),
        "offline_generation": generator.offline,
        "retrieval": retrieval_summary, "gate": gate,
        "citation_accuracy": (round(citation_ok / citation_checked, 4)
                              if citation_checked else None),
        "citations_checked": citation_checked,
        "latency_ms": round(sum(latencies) / len(latencies), 1),
        "failures": dict(failures), "results": results,
    }
    out = settings.paths.eval_dir / f"eval_{args.split}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nreport -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
