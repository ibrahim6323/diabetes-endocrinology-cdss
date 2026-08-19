"""Day 1 — Document Ingestion Layer.

Turns official guideline PDFs into a retrieval-ready vector index:

    download -> structured parse -> section-aware chunk -> embed -> index

Structure is read from each PDF's bookmark outline rather than guessed from
font sizes, so every chunk carries an exact section path and page range — which
is what the Day 3 citation engine needs.

Run:
    python day1_ingestion.py                      # build the index
    python day1_ingestion.py --self-test          # build, then validate it
    python day1_ingestion.py --docs nice-ng28 --target-chars 800
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np

from cdss.chunk import chunk_document
from cdss.corpus import Document, active
from cdss.download import fetch_all
from cdss.embed import Embedder
from cdss.logging_utils import configure_logging, get_logger, log_event
from cdss.parse import ParsedDoc, parse_pdf
from cdss.vectorstore import VectorStore
from config import SETTINGS, Settings

log = get_logger("cdss.day1")


class IngestionError(RuntimeError):
    """Raised when the corpus cannot be turned into a usable index."""


# --------------------------------------------------------------------- stages

def download_corpus(settings: Settings, force: bool = False) -> list[dict]:
    """Fetch the approved PDFs and record provenance (URL, SHA-256, size)."""
    docs: list[Document] = active(settings.ingestion.doc_ids)
    if not docs:
        raise IngestionError("no documents enabled in cdss/corpus.py")

    log.info("Downloading %d document(s)", len(docs))
    manifest = fetch_all(docs, settings.paths.pdf_dir, force=force)
    for entry in manifest:
        log_event(log, f"document ready: {entry['ref']}",
                  doc_id=entry["doc_id"], bytes=entry["bytes"],
                  sha256=entry["sha256"][:16], status=entry["status"])
    return manifest


def parse_corpus(manifest: list[dict]) -> list[tuple[ParsedDoc, dict]]:
    """Structured extraction: outline -> sections, pdfplumber -> page text."""
    parsed: list[tuple[ParsedDoc, dict]] = []
    for entry in manifest:
        path = Path(entry["local_path"])
        if not path.exists():
            raise IngestionError(f"missing PDF for {entry['doc_id']}: {path}")
        try:
            doc = parse_pdf(path, entry["doc_id"])
        except Exception as exc:  # a corrupt PDF must name itself in the error
            raise IngestionError(f"failed to parse {entry['doc_id']} ({path}): {exc}") from exc
        if not doc.sections:
            raise IngestionError(f"{entry['doc_id']} produced no sections")
        parsed.append((doc, entry))
        log_event(log, f"parsed {entry['ref']}", doc_id=entry["doc_id"],
                  pages=doc.n_pages, sections=len(doc.sections), chars=len(doc.text))
    return parsed


def chunk_corpus(parsed: list[tuple[ParsedDoc, dict]], settings: Settings) -> list[dict]:
    """Section-aware chunking with page ranges and pre-rendered citations."""
    cfg = settings.ingestion
    chunks: list[dict] = []
    for doc, meta in parsed:
        produced = chunk_document(
            doc, meta,
            target_chars=cfg.target_chars,
            overlap_chars=cfg.overlap_chars,
            min_chars=cfg.min_chars,
            drop_front_matter=cfg.drop_front_matter,
        )
        chunks.extend(c.to_dict() for c in produced)
        log_event(log, f"chunked {meta['ref']}", doc_id=meta["doc_id"],
                  chunks=len(produced))
    if not chunks:
        raise IngestionError("chunking produced nothing — check the parse stage")
    return chunks


def embed_chunks(chunks: list[dict], settings: Settings) -> tuple[np.ndarray, Embedder]:
    """Encode chunk text into normalised vectors."""
    embedder = Embedder(settings.embedding.model_name,
                        batch_size=settings.embedding.batch_size,
                        device=settings.embedding.device)
    vectors = embedder.encode_passages([c["text"] for c in chunks])
    if vectors.shape[0] != len(chunks):
        raise IngestionError(
            f"embedding count mismatch: {vectors.shape[0]} vectors vs {len(chunks)} chunks")
    log_event(log, "embedded corpus", model=settings.embedding.model_name,
              vectors=int(vectors.shape[0]), dim=int(vectors.shape[1]))
    return vectors, embedder


def index_chunks(chunks: list[dict], vectors: np.ndarray, settings: Settings) -> VectorStore:
    """Persist vectors + metadata into the configured vector database."""
    store = VectorStore(settings.paths.index_dir,
                        backend=settings.vector_store.backend,
                        model_name=settings.embedding.model_name,
                        metric=settings.embedding.metric)
    store.build(chunks, vectors)
    log_event(log, "index built", **store.stats())
    return store


def build_index(settings: Settings = SETTINGS, *, force_download: bool = False) -> dict:
    """Run the whole Day 1 pipeline and write a build report."""
    started = dt.datetime.now(dt.timezone.utc)

    manifest = download_corpus(settings, force=force_download)
    parsed = parse_corpus(manifest)
    chunks = chunk_corpus(parsed, settings)
    vectors, _ = embed_chunks(chunks, settings)
    store = index_chunks(chunks, vectors, settings)

    report = {
        "built_at": started.isoformat(timespec="seconds"),
        "duration_seconds": round(
            (dt.datetime.now(dt.timezone.utc) - started).total_seconds(), 1),
        "documents": manifest,
        "chunking": {
            "target_chars": settings.ingestion.target_chars,
            "overlap_chars": settings.ingestion.overlap_chars,
            "min_chars": settings.ingestion.min_chars,
            "front_matter_dropped": settings.ingestion.drop_front_matter,
        },
        "index": store.stats(),
    }
    (settings.paths.index_dir / "build_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


# ----------------------------------------------------------------- self-test

REQUIRED_CHUNK_FIELDS = (
    "chunk_id", "doc_id", "doc_title", "ref", "section_title", "section_path",
    "content_type", "page_start", "page_end", "citation", "text", "source_url",
)


def self_test(settings: Settings = SETTINGS) -> dict:
    """Validate chunk count, metadata integrity and DB round-trip.

    Returns a report dict; raises IngestionError on the first hard failure so a
    broken index can never be handed to Day 2.
    """
    checks: list[dict] = []

    def record(name: str, ok: bool, detail: str) -> bool:
        checks.append({"check": name, "passed": ok, "detail": detail})
        (log.info if ok else log.error)("%-24s %s — %s",
                                        name, "PASS" if ok else "FAIL", detail)
        return ok

    index_dir = settings.paths.index_dir
    chunks_file = index_dir / "chunks.jsonl"
    if not chunks_file.exists():
        raise IngestionError(f"no index at {index_dir} — run the build first")

    chunks = [json.loads(line) for line in
              chunks_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    ok = record("chunk_count", len(chunks) >= 50, f"{len(chunks)} chunks indexed")

    missing = {field for c in chunks for field in REQUIRED_CHUNK_FIELDS if field not in c}
    ok &= record("metadata_fields", not missing,
                 "all present" if not missing else f"missing {sorted(missing)}")

    bad_pages = [c["chunk_id"] for c in chunks
                 if not (isinstance(c.get("page_start"), int) and c["page_start"] >= 1
                         and c.get("page_end", 0) >= c["page_start"])]
    ok &= record("page_numbers", not bad_pages,
                 "every chunk has a valid page range" if not bad_pages
                 else f"{len(bad_pages)} invalid, e.g. {bad_pages[:3]}")

    empty = [c["chunk_id"] for c in chunks if not c.get("text", "").strip()]
    ok &= record("no_empty_chunks", not empty, f"{len(empty)} empty")

    ids = [c["chunk_id"] for c in chunks]
    ok &= record("unique_chunk_ids", len(ids) == len(set(ids)),
                 f"{len(ids) - len(set(ids))} duplicate ids")

    no_citation = [c["chunk_id"] for c in chunks if not c.get("citation", "").strip()]
    ok &= record("citations_rendered", not no_citation, f"{len(no_citation)} missing")

    # Round-trip: reload the persisted store and run a live query through it.
    store = VectorStore(index_dir).load()
    ok &= record("index_loads", len(store.chunks) == len(chunks),
                 f"store reports {len(store.chunks)} chunks")

    embedder = Embedder(store.model_name or settings.embedding.model_name)
    hits = store.search(embedder.encode_query("HbA1c target for type 2 diabetes"), k=3)
    top = hits[0]["score"] if hits else 0.0
    ok &= record("retrieval_round_trip", bool(hits) and top > 0.4,
                 f"{len(hits)} hits, top score {top:.3f}")

    if not ok:
        raise IngestionError("self-test failed — see the checks above")

    report = {"passed": ok, "n_chunks": len(chunks), "checks": checks,
              "index": store.stats()}
    (index_dir / "day1_selftest.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


# ----------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--docs", nargs="+", default=None,
                        help="doc_ids from cdss/corpus.py (default: the enabled ones)")
    parser.add_argument("--target-chars", type=int, default=None)
    parser.add_argument("--overlap", type=int, default=None)
    parser.add_argument("--backend", choices=["chroma", "numpy"], default=None)
    parser.add_argument("--model", default=None, help="embedding model override")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--self-test", action="store_true",
                        help="validate the index after building it")
    parser.add_argument("--self-test-only", action="store_true",
                        help="skip the build; validate the existing index")
    args = parser.parse_args(argv)

    settings = SETTINGS.model_copy(deep=True)
    if args.docs:
        settings.ingestion.doc_ids = args.docs
    if args.target_chars:
        settings.ingestion.target_chars = args.target_chars
    if args.overlap is not None:
        settings.ingestion.overlap_chars = args.overlap
    if args.backend:
        settings.vector_store.backend = args.backend
    if args.model:
        settings.embedding.model_name = args.model

    configure_logging(settings.paths.log_dir, settings.log_level)

    try:
        if not args.self_test_only:
            report = build_index(settings, force_download=args.force_download)
            print(json.dumps(report["index"], indent=2))
            print(f"\nindex ready -> {settings.paths.index_dir} "
                  f"({report['duration_seconds']}s)")
        if args.self_test or args.self_test_only:
            print("\n=== Day 1 self-test ===")
            result = self_test(settings)
            print(f"\nall {len(result['checks'])} checks passed "
                  f"({result['n_chunks']} chunks)")
    except IngestionError as exc:
        log.error("ingestion failed: %s", exc)
        return 1
    except Exception:
        log.exception("unexpected ingestion failure")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
