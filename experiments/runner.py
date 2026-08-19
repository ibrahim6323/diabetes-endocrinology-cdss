"""Automated experiment runner.

Builds an index variant (corpus subset x chunking strategy x cleaning), runs a
retrieval configuration against a named evaluation split, and appends one row to
`experiments/results.csv`. Every knob that could change a number is recorded in
the row, so a result can be traced back to the exact configuration that produced
it.

Two costs shape the design on a 4-core CPU box:

* **Parsing** 7 PDFs takes ~5 minutes, so parsed documents are cached on disk
  keyed by the PDF's SHA-256 and never re-parsed.
* **Cross-encoder reranking** costs ~0.5 s per query-candidate batch, so sweeps
  run rerank-free and only finalists pay for it. Sweep numbers are therefore
  comparable to each other, not to production.

Run:
    python experiments/runner.py --suite chunking
    python experiments/runner.py --suite retrieval --split validation
    python experiments/runner.py --list
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import pickle
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cdss.chunk import chunk_document
from cdss.corpus import BY_ID, active
from cdss.embed import Embedder
from cdss.logging_utils import configure_logging, get_logger
from cdss.parse import ParsedDoc, parse_pdf
from config import SETTINGS, Settings
from day2_retrieval import HybridRetriever
from evaluation.eval_sets import build_all, get_split
from evaluation.metrics import (bootstrap_ci, classification_metrics, ndcg_at_k,
                                precision_at_k, recall_at_k, reciprocal_rank,
                                roc_auc, summarise_retrieval)

log = get_logger("cdss.experiments")

EXPERIMENTS_DIR = Path(__file__).resolve().parent
RESULTS_CSV = EXPERIMENTS_DIR / "results.csv"
PARSE_CACHE = EXPERIMENTS_DIR / ".parse_cache"
K_VALUES = (1, 3, 5, 10)

CSV_COLUMNS = [
    "experiment_id", "suite", "code_version", "notes", "dataset_version", "documents",
    "chunking_strategy", "chunk_size", "overlap", "min_chars", "dedupe",
    "drop_content_types", "n_chunks", "embedding_model", "retrieval_strategy",
    "bm25_candidates", "dense_candidates", "rrf_k", "top_k", "reranker",
    "rerank_candidates", "gate_signal", "split", "n_queries",
    "recall@1", "recall@3", "recall@5", "recall@10", "precision@1", "precision@5",
    "ndcg@5", "mrr", "top1", "gate_balanced_accuracy", "gate_roc_auc",
    "false_acceptance_rate", "false_rejection_rate", "latency_ms_per_query",
    "build_seconds",
]


# --------------------------------------------------------------------- config

@dataclass
class IndexSpec:
    """Everything that changes what ends up in the index."""
    doc_ids: list[str] | None = None
    strategy: str = "section"          # section | fixed | paragraph | section+parent
    chunk_size: int = 1100
    overlap: int = 150
    min_chars: int = 250
    dedupe: str = "none"               # none | within_doc | all
    dedupe_threshold: float = 0.97
    drop_content_types: tuple[str, ...] = ()
    drop_front_matter: bool = True

    def key(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True,
                                         default=list).encode()).hexdigest()[:12]


@dataclass
class RetrievalSpec:
    """Everything that changes how the index is searched."""
    name: str = "dense+bm25"
    dense_candidates: int = 20
    lexical_candidates: int = 20
    rrf_k: int = 60
    top_k: int = 10
    use_reranker: bool = False
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = 20
    content_type_prior: bool = True


@dataclass
class Variant:
    spec: IndexSpec
    chunks: list[dict]
    vectors: np.ndarray
    build_seconds: float = 0.0
    stats: dict = field(default_factory=dict)


# ------------------------------------------------------------------- building

def code_version() -> str:
    """Hash of the files that decide a metric's value.

    Rows produced by different versions are not comparable: changing how gold
    labels are resolved shifted recall@5 for an unchanged configuration from
    0.685 to 0.600. Stamping the version makes that visible instead of letting
    two suites be read as one experiment.
    """
    root = Path(__file__).resolve().parents[1]
    payload = b"".join(
        (root / name).read_bytes() for name in
        ("experiments/runner.py", "evaluation/eval_sets.py", "evaluation/metrics.py",
         "cdss/chunk.py", "cdss/parse.py", "day2_retrieval.py"))
    return hashlib.sha256(payload).hexdigest()[:8]


def _parser_version() -> str:
    """Hash of the parser source, so edits to it invalidate cached parses.

    Keying only on the PDF let a fixed extraction bug persist in the cache and
    silently affect every later experiment.
    """
    source = (Path(__file__).resolve().parents[1] / "cdss" / "parse.py").read_bytes()
    return hashlib.sha256(source).hexdigest()[:8]


def _parse_cached(doc_id: str, path: Path, sha: str) -> ParsedDoc:
    PARSE_CACHE.mkdir(parents=True, exist_ok=True)
    cache_file = PARSE_CACHE / f"{doc_id}-{sha[:16]}-{_parser_version()}.pkl"
    if cache_file.exists():
        return pickle.loads(cache_file.read_bytes())
    parsed = parse_pdf(path, doc_id)
    cache_file.write_bytes(pickle.dumps(parsed))
    return parsed


def load_parsed(settings: Settings, doc_ids: list[str] | None) -> list[tuple[ParsedDoc, dict]]:
    manifest = json.loads(
        (settings.paths.pdf_dir / "manifest.json").read_text(encoding="utf-8"))
    wanted = set(doc_ids) if doc_ids else {d.doc_id for d in active(None)}
    out = []
    for entry in manifest:
        if entry["doc_id"] not in wanted:
            continue
        parsed = _parse_cached(entry["doc_id"], Path(entry["local_path"]), entry["sha256"])
        out.append((parsed, entry))
    return out


def _rechunk_fixed(doc: ParsedDoc, meta: dict, size: int, overlap: int) -> list[dict]:
    """Fixed-size windows over the document text, ignoring section structure.

    The baseline section-aware chunking is compared against this to show what
    the structure is actually worth.
    """
    from cdss.chunk import Chunk, _citation

    text = doc.text
    step = max(size - overlap, 100)
    chunks: list[dict] = []
    for start in range(0, len(text), step):
        piece = text[start:start + size].strip()
        if len(piece) < 80:
            continue
        page_start = next((p["page"] for p in doc.pages
                           if p["start"] <= start < p["end"]), 1)
        page_end = next((p["page"] for p in doc.pages
                         if p["start"] <= start + len(piece) - 1 < p["end"]), page_start)
        section = next((s for s in doc.sections if s.start <= start < s.end), None)
        idx = len(chunks)
        chunks.append(Chunk(
            chunk_id=f"{doc.doc_id}#{idx:04d}", doc_id=doc.doc_id,
            doc_title=meta["title"], ref=meta["ref"], publisher=meta["publisher"],
            source_url=meta["url"], landing_page=meta["landing_page"],
            last_updated=meta["last_updated"],
            section_path=section.path if section else [meta["title"]],
            section_title=section.title if section else meta["title"],
            section_number=section.section_number if section else "",
            content_type="other", recommendation_ids=[],
            page_start=page_start, page_end=max(page_end, page_start),
            char_start=start, char_end=start + len(piece),
            chunk_index=idx, n_chars=len(piece), n_words=len(piece.split()),
            text=piece,
            citation=_citation(meta["ref"], section.section_number if section else "",
                               section.title if section else meta["title"],
                               page_start, max(page_end, page_start)),
        ).to_dict())
    return chunks


def _dedupe(chunks: list[dict], vectors: np.ndarray, mode: str,
            threshold: float) -> tuple[list[dict], np.ndarray, int]:
    """Drop near-duplicate chunks.

    `within_doc` only removes repeats inside one guideline. Cross-document
    near-duplicates are deliberately kept: NG28 and NG17 state the same
    recommendation for different populations, and dropping either would make one
    population unanswerable.
    """
    if mode == "none" or len(chunks) < 2:
        return chunks, vectors, 0

    similarity = vectors @ vectors.T
    np.fill_diagonal(similarity, 0.0)
    drop: set[int] = set()
    for i in range(len(chunks)):
        if i in drop:
            continue
        for j in range(i + 1, len(chunks)):
            if j in drop or similarity[i, j] < threshold:
                continue
            same_doc = chunks[i]["doc_id"] == chunks[j]["doc_id"]
            if mode == "within_doc" and not same_doc:
                continue
            # Keep the longer chunk: it carries at least as much evidence.
            drop.add(j if chunks[j]["n_chars"] <= chunks[i]["n_chars"] else i)

    keep = [i for i in range(len(chunks)) if i not in drop]
    return [chunks[i] for i in keep], vectors[keep], len(drop)


def build_variant(spec: IndexSpec, settings: Settings,
                  embedder: Embedder) -> Variant:
    started = time.perf_counter()
    parsed = load_parsed(settings, spec.doc_ids)

    chunks: list[dict] = []
    for doc, meta in parsed:
        if spec.strategy == "fixed":
            produced = _rechunk_fixed(doc, meta, spec.chunk_size, spec.overlap)
        else:
            produced = [c.to_dict() for c in chunk_document(
                doc, meta, target_chars=spec.chunk_size, overlap_chars=spec.overlap,
                min_chars=spec.min_chars, drop_front_matter=spec.drop_front_matter)]
        chunks.extend(produced)

    if spec.drop_content_types:
        chunks = [c for c in chunks
                  if c.get("content_type") not in spec.drop_content_types]

    vectors = embedder.encode_passages([c["text"] for c in chunks], show_progress=False)
    chunks, vectors, dropped = _dedupe(chunks, vectors, spec.dedupe, spec.dedupe_threshold)

    return Variant(spec=spec, chunks=chunks, vectors=vectors,
                   build_seconds=round(time.perf_counter() - started, 1),
                   stats={"dropped_duplicates": dropped,
                          "documents": sorted({c["doc_id"] for c in chunks})})


# ----------------------------------------------------------------- evaluation

def keyword_gold(query, chunks: list[dict]) -> set[str]:
    """Relevance label for hand-written clinical queries.

    Computed over the **whole index**, not over what was retrieved. Deriving it
    from the results would make recall trivially 1.0 whenever anything matched.
    """
    return {c["chunk_id"] for c in chunks
            if c["ref"] in query.expected_refs
            and any(k.lower() in c["text"].lower() for k in query.expected_keywords)}


def _settings_for(spec: RetrievalSpec, base: Settings) -> Settings:
    settings = base.model_copy(deep=True)
    settings.retrieval.dense_candidates = spec.dense_candidates
    settings.retrieval.lexical_candidates = spec.lexical_candidates
    settings.retrieval.rrf_k = spec.rrf_k
    settings.retrieval.top_k = spec.top_k
    settings.retrieval.use_reranker = spec.use_reranker
    settings.retrieval.reranker_model = spec.reranker_model
    settings.retrieval.rerank_candidates = spec.rerank_candidates
    if not spec.content_type_prior:
        settings.retrieval.content_type_boost = {}
    return settings


def evaluate(variant: Variant, retrieval: RetrievalSpec, split: str,
             base: Settings, embedder: Embedder,
             queries=None) -> dict:
    """Retrieval quality plus scope-gate separability on one split."""
    settings = _settings_for(retrieval, base)
    retriever = HybridRetriever(settings, chunks=variant.chunks,
                                vectors=variant.vectors, embedder=embedder)

    if queries is None:
        raise ValueError(
            "pass a fixed query set: rebuilding queries per variant would let a "
            "variant be graded on its own contents, so removing a document would "
            "also remove the questions about it")
    rows = get_split(queries, split)
    answerable = [q for q in rows if q.answerable is True]
    negatives = [q for q in rows if q.answerable is False]

    per_query, latencies = [], []
    pos_scores, neg_scores = [], []

    for query in answerable:
        started = time.perf_counter()
        result = retriever.retrieve(query.query, top_k=retrieval.top_k)
        latencies.append((time.perf_counter() - started) * 1000)
        ids = [c.chunk_id for c in result.chunks]

        # Resolved against this variant's chunks so one label set stays valid
        # across chunking changes.
        gold = query.resolve_gold(variant.chunks)
        if not gold:
            gold = keyword_gold(query, variant.chunks)
        entry = {"id": query.id, "kind": query.kind}
        for k in K_VALUES:
            entry[f"recall@{k}"] = recall_at_k(ids, gold, k)
            entry[f"precision@{k}"] = precision_at_k(ids, gold, k)
            entry[f"ndcg@{k}"] = ndcg_at_k(ids, gold, k)
        entry["mrr"] = reciprocal_rank(ids, gold)
        entry["top1"] = 1.0 if ids and ids[0] in gold else 0.0
        per_query.append(entry)
        pos_scores.append(_gate_score(result, retrieval))

    for query in negatives:
        started = time.perf_counter()
        result = retriever.retrieve(query.query, top_k=retrieval.top_k)
        latencies.append((time.perf_counter() - started) * 1000)
        neg_scores.append(_gate_score(result, retrieval))

    summary = summarise_retrieval(per_query, K_VALUES) if per_query else {}

    gate: dict = {}
    if pos_scores and neg_scores:
        from evaluation.metrics import best_threshold
        lo, hi, step = ((-12.0, 12.0, 0.1) if retrieval.use_reranker
                        else (0.30, 0.96, 0.005))
        threshold, balanced = best_threshold(pos_scores, neg_scores, lo, hi, step)
        predictions = [1 if s >= threshold else 0 for s in pos_scores + neg_scores]
        truth = [1] * len(pos_scores) + [0] * len(neg_scores)
        gate = {**classification_metrics(truth, predictions),
                "threshold": threshold,
                "balanced_accuracy": balanced,
                "roc_auc": roc_auc(pos_scores, neg_scores)}

    return {"retrieval": summary, "gate": gate, "n_queries": len(rows),
            "n_answerable": len(answerable), "n_negative": len(negatives),
            "latency_ms": round(float(np.mean(latencies)), 1) if latencies else 0.0,
            "per_query": per_query}


def _gate_score(result, retrieval: RetrievalSpec) -> float:
    if retrieval.use_reranker and result.top_rerank_score is not None:
        return result.top_rerank_score
    return result.top_score


# -------------------------------------------------------------------- logging

def record(experiment_id: str, suite: str, spec: IndexSpec, retrieval: RetrievalSpec,
           variant: Variant, split: str, result: dict, notes: str = "") -> dict:
    r = result["retrieval"]
    g = result["gate"]

    def metric(name: str) -> float:
        return r.get(name, {}).get("mean", 0.0) if r else 0.0

    row = {
        "experiment_id": experiment_id, "suite": suite,
        "code_version": code_version(), "notes": notes,
        "dataset_version": "|".join(sorted(variant.stats.get("documents", []))),
        "documents": len(variant.stats.get("documents", [])),
        "chunking_strategy": spec.strategy, "chunk_size": spec.chunk_size,
        "overlap": spec.overlap, "min_chars": spec.min_chars,
        "dedupe": f"{spec.dedupe}@{spec.dedupe_threshold}" if spec.dedupe != "none" else "none",
        "drop_content_types": "|".join(spec.drop_content_types) or "-",
        "n_chunks": len(variant.chunks),
        "embedding_model": SETTINGS.embedding.model_name,
        "retrieval_strategy": retrieval.name,
        "bm25_candidates": retrieval.lexical_candidates,
        "dense_candidates": retrieval.dense_candidates,
        "rrf_k": retrieval.rrf_k, "top_k": retrieval.top_k,
        "reranker": retrieval.reranker_model if retrieval.use_reranker else "-",
        "rerank_candidates": retrieval.rerank_candidates if retrieval.use_reranker else 0,
        "gate_signal": "rerank" if retrieval.use_reranker else "cosine",
        "split": split, "n_queries": result["n_queries"],
        "recall@1": metric("recall@1"), "recall@3": metric("recall@3"),
        "recall@5": metric("recall@5"), "recall@10": metric("recall@10"),
        "precision@1": metric("precision@1"), "precision@5": metric("precision@5"),
        "ndcg@5": metric("ndcg@5"), "mrr": metric("mrr"), "top1": metric("top1"),
        "gate_balanced_accuracy": g.get("balanced_accuracy", ""),
        "gate_roc_auc": g.get("roc_auc", ""),
        "false_acceptance_rate": g.get("false_acceptance_rate", ""),
        "false_rejection_rate": g.get("false_rejection_rate", ""),
        "latency_ms_per_query": result["latency_ms"],
        "build_seconds": variant.build_seconds,
    }

    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    exists = RESULTS_CSV.exists()
    with RESULTS_CSV.open("a", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        if not exists:
            writer.writeheader()
        writer.writerow(row)
    return row


def print_row(row: dict) -> None:
    print(f"  {row['experiment_id']:<26} chunks={row['n_chunks']:<5} "
          f"top1={row['top1']:.3f} mrr={row['mrr']:.3f} "
          f"r@5={row['recall@5']:.3f} nDCG@5={row['ndcg@5']:.3f} "
          f"gate={row['gate_balanced_accuracy'] or '-'} "
          f"auc={row['gate_roc_auc'] or '-'} {row['latency_ms_per_query']:.0f}ms")
