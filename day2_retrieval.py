"""Day 2 — Retrieval Layer.

Hybrid retrieval over the Day 1 index:

    dense (vector DB)  ─┐
                        ├─ Reciprocal Rank Fusion ─ cross-encoder rerank ─ top-k
    lexical (BM25)     ─┘

Dense search catches paraphrase ("how often to check long-term sugar control"
-> "Measure HbA1c levels every 3 to 6 months"); BM25 catches exact clinical
tokens dense embeddings blur (drug names, "1.5.7", "48 mmol/mol"). RRF merges
them without needing the two score scales to be comparable, and the
cross-encoder re-reads each candidate against the query for final precision.

Every hit keeps its per-stage scores so retrieval stays explainable and the
Day 4 confidence threshold has an honest, comparable number to work with
(the exact cosine similarity, not a fused rank).

Run:
    python day2_retrieval.py "What HbA1c target should I aim for on metformin?"
    python day2_retrieval.py --explain --k 8 "insulin regimen for type 1 diabetes"
    python day2_retrieval.py --self-test
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from cdss.embed import Embedder
from cdss.logging_utils import configure_logging, get_logger, log_event
from cdss.schemas import RetrievalResult, RetrievedChunk
from cdss.vectorstore import VectorStore
from config import SETTINGS, Settings

log = get_logger("cdss.day2")

TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-/\.]*")


class RetrieverError(RuntimeError):
    """Raised when the index is missing or unusable."""


def tokenize(text: str) -> list[str]:
    """Lowercase word/number tokens, keeping clinical forms like `1.5.7`,
    `sglt-2` and `48` intact."""
    return TOKEN_RE.findall(text.lower())


class HybridRetriever:
    """Dense + lexical retrieval with fusion, reranking and score logging."""

    def __init__(self, settings: Settings = SETTINGS, *,
                 chunks: list[dict] | None = None,
                 vectors: np.ndarray | None = None,
                 embedder: Embedder | None = None):
        """Load the persisted index, or wrap an in-memory one.

        The in-memory path exists so the experiment runner can evaluate index
        variants without writing each one to disk, using exactly the same
        retrieval code as production rather than a re-implementation.
        """
        self.settings = settings
        self.cfg = settings.retrieval
        index_dir = settings.paths.index_dir

        if chunks is not None and vectors is not None:
            self.chunks = chunks
            self.vectors = np.asarray(vectors, dtype="float32")
            self.store = None
            self.embedder = embedder or Embedder(settings.embedding.model_name)
        else:
            chunks_file = index_dir / "chunks.jsonl"
            if not chunks_file.exists():
                raise RetrieverError(
                    f"no index at {index_dir} — run `python day1_ingestion.py` first")

            self.chunks = [json.loads(line) for line in
                           chunks_file.read_text(encoding="utf-8").splitlines()
                           if line.strip()]
            if not self.chunks:
                raise RetrieverError(f"{chunks_file} is empty")

            self.store = VectorStore(index_dir).load()
            self.embedder = embedder or Embedder(
                self.store.model_name or settings.embedding.model_name)

            # Exact vectors sit alongside the DB so every candidate — including
            # ones only BM25 found — gets a true cosine score for the gate.
            vectors_file = index_dir / "vectors.npy"
            if not vectors_file.exists():
                raise RetrieverError(f"missing {vectors_file}; rebuild the index")
            self.vectors = np.load(vectors_file)

        self.by_id = {c["chunk_id"]: i for i, c in enumerate(self.chunks)}
        if self.vectors.shape[0] != len(self.chunks):
            raise RetrieverError(
                f"index inconsistent: {self.vectors.shape[0]} vectors vs "
                f"{len(self.chunks)} chunks — rebuild with day1_ingestion.py")

        self._bm25 = self._build_bm25() if self.cfg.lexical_candidates > 0 else None
        self._reranker = None

        log_event(log, "retriever ready", chunks=len(self.chunks),
                  backend=self.store.backend if self.store else "in-memory",
                  lexical=self._bm25 is not None,
                  reranker=self.cfg.reranker_model if self.cfg.use_reranker else None)

    # ------------------------------------------------------------- components

    def _build_bm25(self):
        try:
            from rank_bm25 import BM25Okapi
        except ImportError:
            log.warning("rank_bm25 not installed — running dense-only retrieval")
            return None
        corpus = [tokenize(f"{c.get('section_title','')} {c['text']}") for c in self.chunks]
        return BM25Okapi(corpus)

    @property
    def reranker(self):
        """Cross-encoder, loaded on first use (~80 MB download)."""
        if self._reranker is None and self.cfg.use_reranker:
            from sentence_transformers import CrossEncoder
            log.info("loading reranker %s", self.cfg.reranker_model)
            self._reranker = CrossEncoder(self.cfg.reranker_model)
        return self._reranker

    # ---------------------------------------------------------------- stages

    def _allowed(self, doc_ids: list[str] | None) -> set[str] | None:
        """Chunk ids permitted by a document filter, or None for no filter."""
        if not doc_ids:
            return None
        allowed = {c["chunk_id"] for c in self.chunks if c["doc_id"] in set(doc_ids)}
        if not allowed:
            log.warning("document filter %s matched no chunks — ignoring it", doc_ids)
            return None
        return allowed

    def _dense(self, query_vec: np.ndarray, n: int,
               allowed: set[str] | None) -> dict[str, int]:
        """chunk_id -> rank (0-based) from the vector database."""
        # Over-fetch when filtering so the filter cannot starve the candidate pool.
        fetch = min(n * 3 if allowed else n, len(self.chunks))
        if self.store is not None:
            hits = self.store.search(query_vec, k=fetch)
        else:  # in-memory variant: exact cosine over the same vectors
            scores = self.vectors @ np.asarray(query_vec, dtype="float32")
            order = np.argsort(-scores)[:fetch]
            hits = [{"chunk_id": self.chunks[int(i)]["chunk_id"]} for i in order]
        ranks: dict[str, int] = {}
        for hit in hits:
            if allowed is not None and hit["chunk_id"] not in allowed:
                continue
            ranks[hit["chunk_id"]] = len(ranks)
            if len(ranks) >= n:
                break
        return ranks

    def _lexical(self, query: str, n: int,
                 allowed: set[str] | None) -> tuple[dict[str, int], dict[str, float]]:
        """chunk_id -> rank, plus raw BM25 scores."""
        if self._bm25 is None or n <= 0:
            return {}, {}
        scores = self._bm25.get_scores(tokenize(query))
        ranks, raw = {}, {}
        for idx in np.argsort(-scores):
            if scores[idx] <= 0:  # no term overlap at all
                break
            chunk_id = self.chunks[idx]["chunk_id"]
            if allowed is not None and chunk_id not in allowed:
                continue
            ranks[chunk_id] = len(ranks)
            raw[chunk_id] = float(scores[idx])
            if len(ranks) >= n:
                break
        return ranks, raw

    def _fuse(self, dense: dict[str, int], lexical: dict[str, int]) -> dict[str, float]:
        """Reciprocal Rank Fusion: 1/(k+rank) summed across both arms.

        Rank-based, so the incomparable cosine and BM25 scales never have to be
        normalised against each other.
        """
        k = self.cfg.rrf_k
        fused: dict[str, float] = {}
        for ranks in (dense, lexical):
            for chunk_id, rank in ranks.items():
                fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (k + rank + 1)
        return fused

    def _cosine(self, query_vec: np.ndarray, chunk_id: str) -> float:
        return float(self.vectors[self.by_id[chunk_id]] @ query_vec)

    # ------------------------------------------------------------------- API

    def retrieve(self, query: str, top_k: int | None = None,
                 doc_ids: list[str] | None = None) -> RetrievalResult:
        """Run the full hybrid pipeline for one query.

        `doc_ids` restricts retrieval to those documents (falls back to
        `settings.retrieval.doc_ids`); None searches the whole corpus.
        """
        query = (query or "").strip()
        if not query:
            raise ValueError("query must not be empty")
        top_k = top_k or self.cfg.top_k
        allowed = self._allowed(doc_ids if doc_ids is not None else self.cfg.doc_ids)
        started = time.perf_counter()

        query_vec = self.embedder.encode_query(query)
        dense_ranks = self._dense(query_vec, self.cfg.dense_candidates, allowed)
        lexical_ranks, lexical_raw = self._lexical(
            query, self.cfg.lexical_candidates, allowed)
        fused = self._fuse(dense_ranks, lexical_ranks)

        if not fused:
            log_event(log, "no retrieval hits", query=query)
            return RetrievalResult(query=query, elapsed_ms=_ms(started))

        candidates = sorted(fused, key=lambda cid: -fused[cid])[:self.cfg.rerank_candidates]

        rerank_scores: dict[str, float] = {}
        if self.cfg.use_reranker and self.reranker is not None:
            pairs = [(query, self.chunks[self.by_id[cid]]["text"]) for cid in candidates]
            raw = self.reranker.predict(pairs, show_progress_bar=False)
            rerank_scores = {cid: float(score) for cid, score in zip(candidates, raw)}
            kept = [cid for cid in candidates
                    if rerank_scores[cid] >= self.settings.safety.min_rerank_score]
            # Never return nothing on the reranker's account — the safety layer
            # owns the answer/refuse decision and needs the evidence to judge.
            candidates = kept or candidates

        ranked = self._score_and_sort(candidates, query_vec, fused,
                                      lexical_raw, rerank_scores)[:top_k]

        result = RetrievalResult(
            query=query,
            chunks=ranked,
            dense_hits=len(dense_ranks),
            lexical_hits=len(lexical_ranks),
            reranked=bool(rerank_scores),
            top_score=max((c.dense_score or 0.0) for c in ranked) if ranked else 0.0,
            top_rerank_score=(max(c.rerank_score for c in ranked
                                  if c.rerank_score is not None)
                              if ranked and any(c.rerank_score is not None for c in ranked)
                              else None),
            elapsed_ms=_ms(started),
        )
        log_event(log, "retrieval complete", query=query, returned=len(ranked),
                  dense_hits=result.dense_hits, lexical_hits=result.lexical_hits,
                  reranked=result.reranked, top_cosine=round(result.top_score, 4),
                  elapsed_ms=round(result.elapsed_ms, 1),
                  scores=[{"chunk_id": c.chunk_id, "cosine": round(c.dense_score or 0, 4),
                           "rerank": None if c.rerank_score is None else round(c.rerank_score, 3),
                           "final": round(c.final_score, 4)} for c in ranked])
        return result

    def _score_and_sort(self, candidates: list[str], query_vec: np.ndarray,
                        fused: dict[str, float], lexical_raw: dict[str, float],
                        rerank_scores: dict[str, float]) -> list[RetrievedChunk]:
        """Assemble typed hits and order them by the final ranking score."""
        norm = _normaliser(list(rerank_scores.values())) if rerank_scores else None
        max_fused = max(fused.values()) or 1.0

        hits: list[RetrievedChunk] = []
        for chunk_id in candidates:
            raw = self.chunks[self.by_id[chunk_id]]
            base = (norm(rerank_scores[chunk_id]) if norm is not None
                    else fused[chunk_id] / max_fused)
            prior = self.cfg.content_type_boost.get(raw.get("content_type", "other"), 1.0)
            section_path = raw.get("section_path", [])
            hits.append(RetrievedChunk(
                chunk_id=chunk_id,
                text=raw["text"],
                doc_id=raw["doc_id"],
                doc_title=raw["doc_title"],
                ref=raw["ref"],
                section_title=raw.get("section_title", ""),
                section_path=" > ".join(section_path) if isinstance(section_path, list)
                             else str(section_path),
                section_number=raw.get("section_number", ""),
                content_type=raw.get("content_type", "other"),
                page_start=raw["page_start"],
                page_end=raw["page_end"],
                citation=raw.get("citation", ""),
                source_url=raw.get("source_url", ""),
                dense_score=round(self._cosine(query_vec, chunk_id), 4),
                lexical_score=round(lexical_raw.get(chunk_id, 0.0), 4) or None,
                fused_score=round(fused[chunk_id], 6),
                rerank_score=rerank_scores.get(chunk_id),
                final_score=round(base * prior, 4),
            ))

        hits.sort(key=lambda c: -c.final_score)
        for rank, hit in enumerate(hits, 1):
            hit.rank = rank
        return hits

    def explain_retrieval(self, query: str, top_k: int | None = None,
                          width: int = 300) -> str:
        """Pretty-print the retrieved chunks with every score and their metadata.

        This is what gets shown before generation, so a judge can see exactly
        which evidence the answer was allowed to use.
        """
        result = self.retrieve(query, top_k)
        lines = [
            f"Query      : {result.query}",
            f"Pipeline   : dense={result.dense_hits} lexical={result.lexical_hits} "
            f"reranked={result.reranked} in {result.elapsed_ms:.0f} ms",
            f"Top cosine : {result.top_score:.4f} "
            f"(threshold {self.settings.safety.min_top_similarity})",
            "-" * 100,
        ]
        if not result.chunks:
            lines.append("no chunks retrieved")
            return "\n".join(lines)

        for hit in result.chunks:
            rerank = "n/a" if hit.rerank_score is None else f"{hit.rerank_score:+.3f}"
            lexical = "n/a" if hit.lexical_score is None else f"{hit.lexical_score:.2f}"
            text = " ".join(hit.text.split())
            lines += [
                f"[{hit.rank}] {hit.citation}",
                f"    final={hit.final_score:.4f}  cosine={hit.dense_score:.4f}  "
                f"bm25={lexical}  rerank={rerank}  type={hit.content_type}",
                f"    doc: {hit.doc_title} ({hit.ref})   pages: {hit.pages}",
                f"    section: {hit.section_path or hit.section_title}",
                f"    {text[:width]}{'…' if len(text) > width else ''}",
                "",
            ]
        return "\n".join(lines)


def _ms(started: float) -> float:
    return (time.perf_counter() - started) * 1000.0


def _normaliser(scores: list[float]):
    """Map cross-encoder logits onto 0-1 within this candidate set."""
    low, high = min(scores), max(scores)
    if high - low < 1e-9:
        return lambda value: 1.0
    return lambda value: (value - low) / (high - low)


@lru_cache(maxsize=1)
def get_retriever() -> HybridRetriever:
    """Process-wide retriever — loading the models twice is the slow path."""
    return HybridRetriever(SETTINGS)


# ----------------------------------------------------------------- self-test

SELF_TEST_QUERIES = [
    ("How often should HbA1c be measured?", "hba1c"),
    ("When is metformin offered first line in type 2 diabetes?", "metformin"),
    ("Which insulin regimen is recommended for adults with type 1 diabetes?", "insulin"),
    ("How should severe hypoglycaemia be treated?", "hypoglyc"),
]


def self_test(settings: Settings = SETTINGS) -> dict:
    """Each probe must return hits whose text contains the expected keyword."""
    retriever = HybridRetriever(settings)
    checks = []
    for query, keyword in SELF_TEST_QUERIES:
        result = retriever.retrieve(query)
        found = any(keyword in c.text.lower() for c in result.chunks)
        above = result.top_score >= settings.safety.min_top_similarity
        checks.append({"query": query, "keyword": keyword, "hit": found,
                       "top_cosine": round(result.top_score, 4),
                       "above_threshold": above,
                       "top_citation": result.chunks[0].citation if result.chunks else None})
        status = "PASS" if found and above else "FAIL"
        log.info("%-4s %-52s cosine=%.3f  %s", status, query[:52],
                 result.top_score, checks[-1]["top_citation"])
    passed = all(c["hit"] and c["above_threshold"] for c in checks)
    return {"passed": passed, "checks": checks}


# ----------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query", nargs="*", help="the clinical question")
    parser.add_argument("--k", type=int, default=None, help="chunks to return")
    parser.add_argument("--explain", action="store_true",
                        help="print full scores and metadata (default for a bare query)")
    parser.add_argument("--json", action="store_true", help="emit the raw result as JSON")
    parser.add_argument("--doc", nargs="+", default=None,
                        help="restrict retrieval to these doc_ids, e.g. nice-ng28")
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--no-lexical", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    settings = SETTINGS.model_copy(deep=True)
    if args.no_rerank:
        settings.retrieval.use_reranker = False
    if args.no_lexical:
        settings.retrieval.lexical_candidates = 0
    if args.doc:
        settings.retrieval.doc_ids = args.doc
    configure_logging(settings.paths.log_dir, settings.log_level)

    try:
        if args.self_test:
            result = self_test(settings)
            print(json.dumps(result, indent=2))
            return 0 if result["passed"] else 1

        query = " ".join(args.query).strip()
        if not query:
            parser.error("give a query, or use --self-test")

        retriever = HybridRetriever(settings)
        if args.json:
            print(retriever.retrieve(query, args.k).model_dump_json(indent=2))
        else:
            print(retriever.explain_retrieval(query, args.k))
    except RetrieverError as exc:
        log.error("%s", exc)
        return 1
    except Exception:
        log.exception("retrieval failed")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
