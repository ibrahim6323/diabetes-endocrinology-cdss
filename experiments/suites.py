"""Experiment suites.

Each suite answers one question, and every suite selects on **validation** only.
The held-out test and challenge splits are never touched here.

    python experiments/suites.py corpus       # which documents earn their place
    python experiments/suites.py chunking     # strategy, size, overlap
    python experiments/suites.py cleaning     # dedupe, dropping low-value chunks
    python experiments/suites.py retrieval    # architectures, fusion, depth
    python experiments/suites.py reranker     # reranker models, quality vs latency
    python experiments/suites.py all
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cdss.embed import Embedder
from cdss.logging_utils import configure_logging, get_logger
from config import SETTINGS
from experiments.runner import (IndexSpec, RetrievalSpec, build_variant, evaluate,
                                print_row, record)

log = get_logger("cdss.suites")

ALL_DOCS = ["nice-ng28", "nice-ng17", "nice-ng3", "nice-ng18",
            "nice-ng19", "nice-ng242", "nice-ng145"]
DIABETES_ONLY = [d for d in ALL_DOCS if d != "nice-ng145"]
CORE_TWO = ["nice-ng28", "nice-ng17"]

BASELINE_INDEX = IndexSpec()
BASELINE_RETRIEVAL = RetrievalSpec()


QUERIES = None  # fixed query set, built once from the full corpus


def fixed_queries(embedder: Embedder, cache: dict):
    """Build the evaluation queries once, from the full corpus.

    Every variant is then graded on the same questions. Rebuilding them per
    variant would mean dropping a document also dropped the questions about it,
    which would make a smaller corpus look artificially good.
    """
    global QUERIES
    if QUERIES is None:
        spec = IndexSpec(doc_ids=ALL_DOCS)
        key = spec.key()
        if key not in cache:
            cache[key] = build_variant(spec, SETTINGS, embedder)
        from evaluation.eval_sets import build_all
        QUERIES = build_all(cache[key].chunks)
    return QUERIES


def run_one(experiment_id: str, suite: str, index_spec: IndexSpec,
            retrieval: RetrievalSpec, split: str, embedder: Embedder,
            notes: str = "", cache: dict | None = None):
    """Build (or reuse) a variant, evaluate it, log the row."""
    cache = cache if cache is not None else {}
    queries = fixed_queries(embedder, cache)
    key = index_spec.key()
    if key not in cache:
        cache[key] = build_variant(index_spec, SETTINGS, embedder)
    variant = cache[key]
    result = evaluate(variant, retrieval, split, SETTINGS, embedder, queries=queries)
    row = record(experiment_id, suite, index_spec, retrieval, variant, split,
                 result, notes)
    print_row(row)
    return row, variant, result


# --------------------------------------------------------------------- suites

def suite_corpus(embedder: Embedder, split: str, cache: dict):
    """Does every document earn its place, and does NG145 add noise?"""
    print("\n=== CORPUS: which documents belong in a Diabetes & Endocrinology RAG ===")
    configs = [
        ("corpus-all-7", ALL_DOCS, "6 diabetes + NG145 thyroid"),
        ("corpus-diabetes-6", DIABETES_ONLY, "diabetes only, no endocrinology"),
        ("corpus-core-2", CORE_TWO, "NG28 + NG17 only"),
        ("corpus-no-ng242", [d for d in ALL_DOCS if d != "nice-ng242"], "drop retinopathy"),
        ("corpus-no-ng19", [d for d in ALL_DOCS if d != "nice-ng19"], "drop foot"),
        ("corpus-no-ng18", [d for d in ALL_DOCS if d != "nice-ng18"], "drop paediatrics"),
    ]
    for experiment_id, docs, notes in configs:
        spec = IndexSpec(doc_ids=docs)
        run_one(experiment_id, "corpus", spec, BASELINE_RETRIEVAL, split,
                embedder, notes, cache)


def suite_chunking(embedder: Embedder, split: str, cache: dict):
    """Strategy, size and overlap."""
    print("\n=== CHUNKING: strategy ===")
    for strategy in ("section", "fixed"):
        spec = IndexSpec(doc_ids=ALL_DOCS, strategy=strategy)
        run_one(f"chunk-strategy-{strategy}", "chunking", spec, BASELINE_RETRIEVAL,
                split, embedder, f"{strategy} chunking at 1100 chars", cache)

    print("\n=== CHUNKING: size (section-aware) ===")
    # ~4 chars per token. Each size costs a full re-embed of the corpus on CPU,
    # so the sweep spans the range rather than filling it in.
    for size, label in ((700, "~175 tok"), (1536, "~384 tok"), (2048, "~512 tok"),
                        (3072, "~768 tok")):
        spec = IndexSpec(doc_ids=ALL_DOCS, chunk_size=size,
                         overlap=min(150, size // 6))
        run_one(f"chunk-size-{size}", "chunking", spec, BASELINE_RETRIEVAL,
                split, embedder, label, cache)

    print("\n=== CHUNKING: overlap ===")
    for overlap in (0, 300):
        spec = IndexSpec(doc_ids=ALL_DOCS, overlap=overlap)
        run_one(f"chunk-overlap-{overlap}", "chunking", spec, BASELINE_RETRIEVAL,
                split, embedder, f"overlap {overlap} chars (150 is the baseline)",
                cache)


def suite_cleaning(embedder: Embedder, split: str, cache: dict):
    """Does removing data help?"""
    print("\n=== CLEANING: deduplication and low-value removal ===")
    configs = [
        ("clean-none", IndexSpec(doc_ids=ALL_DOCS), "baseline"),
        ("clean-dedupe-within", IndexSpec(doc_ids=ALL_DOCS, dedupe="within_doc"),
         "drop near-duplicates inside a document"),
        ("clean-dedupe-all", IndexSpec(doc_ids=ALL_DOCS, dedupe="all"),
         "drop near-duplicates everywhere — expected to hurt, because "
         "cross-document duplicates are the same advice for different populations"),
        ("clean-drop-research-glossary",
         IndexSpec(doc_ids=ALL_DOCS, drop_content_types=("research", "glossary")),
         "drop research recommendations + glossary"),
        ("clean-drop-rationale",
         IndexSpec(doc_ids=ALL_DOCS, drop_content_types=("research", "glossary", "rationale")),
         "also drop committee rationale"),
    ]
    for experiment_id, spec, notes in configs:
        run_one(experiment_id, "cleaning", spec, BASELINE_RETRIEVAL, split,
                embedder, notes, cache)


def suite_retrieval(embedder: Embedder, split: str, cache: dict, best: IndexSpec):
    """Architectures, fusion and depth — reranker off so the sweep is affordable."""
    print("\n=== RETRIEVAL: architectures ===")
    architectures = [
        ("arch-dense-only", RetrievalSpec(name="dense only", lexical_candidates=0)),
        ("arch-bm25-only", RetrievalSpec(name="bm25 only", dense_candidates=0)),
        ("arch-hybrid-rrf", RetrievalSpec(name="dense+bm25 RRF")),
        ("arch-hybrid-no-prior", RetrievalSpec(name="dense+bm25, no content prior",
                                               content_type_prior=False)),
    ]
    for experiment_id, retrieval in architectures:
        run_one(experiment_id, "retrieval", best, retrieval, split, embedder,
                retrieval.name, cache)

    print("\n=== RETRIEVAL: candidate depth ===")
    for depth in (10, 20, 30, 50):
        retrieval = RetrievalSpec(name=f"depth {depth}", dense_candidates=depth,
                                  lexical_candidates=depth)
        run_one(f"depth-{depth}", "retrieval", best, retrieval, split, embedder,
                f"candidates per arm {depth}", cache)

    print("\n=== RETRIEVAL: RRF damping ===")
    for rrf_k in (10, 60, 120):
        retrieval = RetrievalSpec(name=f"rrf_k {rrf_k}", rrf_k=rrf_k)
        run_one(f"rrf-{rrf_k}", "retrieval", best, retrieval, split, embedder,
                f"RRF k={rrf_k}", cache)


def suite_reranker(embedder: Embedder, split: str, cache: dict, best: IndexSpec):
    """Rerankers: quality against latency. Slow — kept to the finalists."""
    print("\n=== RERANKER: models ===")
    models = [
        ("cross-encoder/ms-marco-MiniLM-L-6-v2", "MiniLM-L6, 6 layers (current)"),
        ("cross-encoder/ms-marco-MiniLM-L-4-v2", "MiniLM-L4, 4 layers (faster)"),
        ("cross-encoder/ms-marco-TinyBERT-L-2-v2", "TinyBERT-L2 (fastest)"),
    ]
    for model, notes in models:
        retrieval = RetrievalSpec(name=f"rerank {model.split('/')[-1]}",
                                  use_reranker=True, reranker_model=model,
                                  rerank_candidates=20)
        try:
            run_one(f"rerank-{model.split('/')[-1]}", "reranker", best, retrieval,
                    split, embedder, notes, cache)
        except Exception as exc:
            log.warning("reranker %s failed: %s", model, exc)
            print(f"  {model}: SKIPPED ({type(exc).__name__})")


def suite_combo(embedder: Embedder, split: str, cache: dict, best: IndexSpec):
    """Combine the individually-best retrieval settings, with and without the
    reranker.

    Two settings each gained ~0.10 MRR on their own (RRF k=10, and dropping the
    content-type prior). They may be fixing the same problem, so the combination
    has to be measured rather than assumed additive — and it has to be measured
    *with* the reranker, because production reranks and that can wash out any
    fusion-level gain.
    """
    print("\n=== COMBO: stacking the individual winners ===")
    configs = [
        ("combo-rrf10-noprior",
         RetrievalSpec(name="rrf10 + no prior", rrf_k=10, content_type_prior=False),
         "both winners, no reranker"),
        ("combo-rrf10-noprior-depth10",
         RetrievalSpec(name="rrf10 + no prior + depth10", rrf_k=10,
                       content_type_prior=False, dense_candidates=10,
                       lexical_candidates=10),
         "all three winners, no reranker"),
        ("combo-baseline-reranked",
         RetrievalSpec(name="baseline + reranker", use_reranker=True),
         "current production settings"),
        ("combo-rrf10-noprior-reranked",
         RetrievalSpec(name="rrf10 + no prior + reranker", rrf_k=10,
                       content_type_prior=False, use_reranker=True),
         "winners + reranker — the comparison that decides production"),
    ]
    for experiment_id, retrieval, notes in configs:
        run_one(experiment_id, "combo", best, retrieval, split, embedder, notes, cache)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("suite", choices=["corpus", "chunking", "cleaning",
                                          "retrieval", "reranker", "combo", "all"])
    parser.add_argument("--split", default="validation",
                        choices=["calibration", "validation"],
                        help="test and challenge are never used for selection")
    args = parser.parse_args(argv)

    configure_logging(SETTINGS.paths.log_dir, "WARNING")
    embedder = Embedder(SETTINGS.embedding.model_name)
    cache: dict = {}
    best_index = IndexSpec(doc_ids=ALL_DOCS)

    if args.suite in ("corpus", "all"):
        suite_corpus(embedder, args.split, cache)
    if args.suite in ("chunking", "all"):
        suite_chunking(embedder, args.split, cache)
    if args.suite in ("cleaning", "all"):
        suite_cleaning(embedder, args.split, cache)
    if args.suite in ("retrieval", "all"):
        suite_retrieval(embedder, args.split, cache, best_index)
    if args.suite in ("reranker", "all"):
        suite_reranker(embedder, args.split, cache, best_index)
    if args.suite in ("combo", "all"):
        suite_combo(embedder, args.split, cache, best_index)

    print(f"\nresults -> experiments/results.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
