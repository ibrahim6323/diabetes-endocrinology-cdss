"""Day 1 — embeddings.

Local sentence-transformers model, so the pipeline runs without an API key.
BGE models want an instruction prefix on the *query* side only; that asymmetry
is handled here so callers cannot get it wrong.
"""

from __future__ import annotations

import numpy as np

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIXES = {
    "bge": "Represent this sentence for searching relevant passages: ",
    "e5": "query: ",
}


class Embedder:
    def __init__(self, model_name: str = DEFAULT_MODEL, batch_size: int = 32,
                 device: str | None = None):
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = self.model.get_sentence_embedding_dimension()
        lower = model_name.lower()
        self.query_prefix = next(
            (p for key, p in QUERY_PREFIXES.items() if key in lower), "")
        self.passage_prefix = "passage: " if "e5" in lower else ""

    def encode_passages(self, texts: list[str], show_progress: bool = True) -> np.ndarray:
        payload = [self.passage_prefix + t for t in texts] if self.passage_prefix else texts
        vecs = self.model.encode(payload, batch_size=self.batch_size,
                                 normalize_embeddings=True,
                                 show_progress_bar=show_progress,
                                 convert_to_numpy=True)
        return np.asarray(vecs, dtype="float32")

    def encode_query(self, query: str) -> np.ndarray:
        vec = self.model.encode([self.query_prefix + query],
                                normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vec, dtype="float32")[0]
