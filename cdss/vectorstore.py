"""Day 1 — persisted vector index.

Two interchangeable backends behind one interface:
  chroma  ChromaDB persistent client (default) — a real vector DB with metadata
          filtering, which Day 2/3 can query directly.
  numpy   vectors.npy + chunks.jsonl and an exact cosine scan — zero moving
          parts, useful as the reproducible baseline when comparing retrieval
          settings.

Vectors are L2-normalised on the way in, so cosine similarity is a dot product
and scores land in a comparable 0-1 range for the Day 4 confidence threshold.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

COLLECTION = "guidelines"
# Chroma stores scalars only; list-valued metadata is joined on write.
LIST_FIELDS = ("section_path", "recommendation_ids")


def _flatten(meta: dict) -> dict:
    out = {}
    for k, v in meta.items():
        if k == "text":
            continue
        out[k] = " > ".join(v) if k in LIST_FIELDS and isinstance(v, list) else v
    return out


class VectorStore:
    def __init__(self, path: Path, backend: str = "chroma", dim: int | None = None,
                 model_name: str = "", metric: str = "cosine"):
        self.path = Path(path)
        self.backend = backend
        self.dim = dim
        self.model_name = model_name
        self.metric = metric
        self.path.mkdir(parents=True, exist_ok=True)
        self._chunks: list[dict] = []
        self._vectors: np.ndarray | None = None
        self._collection = None

    # ------------------------------------------------------------------ build
    def build(self, chunks: list[dict], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks vs {len(vectors)} vectors")
        self._chunks = chunks
        self._vectors = np.asarray(vectors, dtype="float32")
        self.dim = int(self._vectors.shape[1])

        (self.path / "chunks.jsonl").write_text(
            "\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n",
            encoding="utf-8")
        np.save(self.path / "vectors.npy", self._vectors)

        if self.backend == "chroma":
            self._build_chroma(chunks, self._vectors)

        (self.path / "index_meta.json").write_text(json.dumps({
            "backend": self.backend,
            "embedding_model": self.model_name,
            "dim": self.dim,
            "metric": self.metric,
            "n_chunks": len(chunks),
            "documents": sorted({c["doc_id"] for c in chunks}),
        }, indent=2), encoding="utf-8")

    def _chroma_client(self):
        import chromadb

        return chromadb.PersistentClient(path=str(self.path / "chroma"))

    def _build_chroma(self, chunks: list[dict], vectors: np.ndarray) -> None:
        client = self._chroma_client()
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
        coll = client.create_collection(
            COLLECTION, metadata={"hnsw:space": "cosine",
                                  "embedding_model": self.model_name})
        step = 500
        for i in range(0, len(chunks), step):
            batch = chunks[i:i + step]
            coll.add(
                ids=[c["chunk_id"] for c in batch],
                embeddings=vectors[i:i + step].tolist(),
                documents=[c["text"] for c in batch],
                metadatas=[_flatten(c) for c in batch],
            )
        self._collection = coll

    # ------------------------------------------------------------------- load
    def load(self) -> "VectorStore":
        meta_file = self.path / "index_meta.json"
        if not meta_file.exists():
            raise FileNotFoundError(f"no index at {self.path} — run build_index first")
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        self.backend = meta.get("backend", self.backend)
        self.model_name = meta.get("embedding_model", "")
        self.dim = meta.get("dim")
        self._chunks = [json.loads(l) for l in
                        (self.path / "chunks.jsonl").read_text(encoding="utf-8").splitlines() if l]
        if self.backend == "chroma":
            self._collection = self._chroma_client().get_collection(COLLECTION)
        else:
            self._vectors = np.load(self.path / "vectors.npy")
        return self

    # ----------------------------------------------------------------- search
    def search(self, query_vector: np.ndarray, k: int = 5,
               where: dict | None = None) -> list[dict]:
        if self.backend == "chroma":
            res = self._collection.query(
                query_embeddings=[np.asarray(query_vector, dtype="float32").tolist()],
                n_results=k, where=where or None,
                include=["documents", "metadatas", "distances"])
            hits = []
            for cid, doc, md, dist in zip(res["ids"][0], res["documents"][0],
                                          res["metadatas"][0], res["distances"][0]):
                hits.append({"chunk_id": cid, "score": round(1.0 - float(dist), 4),
                             "text": doc, **md})
            return hits

        if self._vectors is None:
            self.load()
        scores = self._vectors @ np.asarray(query_vector, dtype="float32")
        order = np.argsort(-scores)[:k]
        return [{**self._chunks[i], "score": round(float(scores[i]), 4)} for i in order]

    @property
    def chunks(self) -> list[dict]:
        return self._chunks

    def stats(self) -> dict:
        by_doc: dict[str, int] = {}
        for c in self._chunks:
            by_doc[c["doc_id"]] = by_doc.get(c["doc_id"], 0) + 1
        lengths = [c["n_chars"] for c in self._chunks] or [0]
        by_type: dict[str, int] = {}
        for c in self._chunks:
            key = c.get("content_type", "other")
            by_type[key] = by_type.get(key, 0) + 1
        return {
            "backend": self.backend,
            "model": self.model_name,
            "dim": self.dim,
            "n_chunks": len(self._chunks),
            "chunks_per_document": by_doc,
            "chunks_per_content_type": by_type,
            "chars_min": min(lengths),
            "chars_mean": int(sum(lengths) / len(lengths)),
            "chars_max": max(lengths),
        }
