"""Central configuration for the Clinical Decision Support system.

Every hyperparameter the four layers depend on lives here, so a run is
reproducible from a single object and tunable from the environment without
touching code. Import `SETTINGS` for the process-wide instance, or build a
variant with `Settings(...)` when sweeping parameters.

Environment overrides use the `CDSS_` prefix and dotted paths, e.g.
`CDSS_RETRIEVAL__TOP_K=8`, `CDSS_GENERATION__MODEL=claude-opus-5`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

ENV_PREFIX = "CDSS_"
PROJECT_ROOT = Path(__file__).resolve().parent


class PathSettings(BaseModel):
    """Filesystem layout. Relative paths resolve against the project root."""

    pdf_dir: Path = Path("data/pdfs")
    index_dir: Path = Path("index")
    eval_dir: Path = Path("evaluation")
    log_dir: Path = Path("logs")

    @field_validator("*", mode="after")
    @classmethod
    def _absolutise(cls, value: Path) -> Path:
        return value if value.is_absolute() else PROJECT_ROOT / value


class IngestionSettings(BaseModel):
    """Day 1 — PDF parsing and section-aware chunking."""

    target_chars: int = Field(1100, ge=200, le=8000,
                              description="Target characters per chunk.")
    overlap_chars: int = Field(150, ge=0, le=1000,
                               description="Overlap between consecutive chunks.")
    min_chars: int = Field(250, ge=0, le=2000,
                           description="Below this, sibling sections are merged.")
    drop_front_matter: bool = True
    doc_ids: list[str] | None = Field(
        None, description="Restrict the corpus to these doc_ids; None = corpus defaults.")

    @field_validator("overlap_chars", mode="after")
    @classmethod
    def _overlap_below_target(cls, value: int, info) -> int:
        target = info.data.get("target_chars")
        if target is not None and value >= target:
            raise ValueError("overlap_chars must be smaller than target_chars")
        return value


class EmbeddingSettings(BaseModel):
    """Embedding model. Runs locally — no API key required."""

    model_name: str = "BAAI/bge-small-en-v1.5"
    batch_size: int = Field(32, ge=1, le=512)
    device: str | None = Field(None, description="None lets torch choose (cuda if present).")
    metric: Literal["cosine"] = "cosine"


class VectorStoreSettings(BaseModel):
    backend: Literal["chroma", "numpy"] = "chroma"
    collection: str = "guidelines"


class RetrievalSettings(BaseModel):
    """Day 2 — hybrid retrieval, fusion and reranking."""

    top_k: int = Field(5, ge=1, le=50, description="Chunks passed to the generator.")
    doc_ids: list[str] | None = Field(
        None, description="Restrict retrieval to these doc_ids; None searches all.")
    dense_candidates: int = Field(20, ge=1, le=200)
    lexical_candidates: int = Field(20, ge=0, le=200,
                                    description="0 disables the BM25 arm.")
    rrf_k: int = Field(
        10, ge=1,
        description="Reciprocal Rank Fusion damping. Measured on validation: "
                    "k=10 scores MRR 0.784 vs 0.679 at k=60 without reranking, "
                    "and the two are identical with reranking on.")
    use_reranker: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    rerank_candidates: int = Field(20, ge=1, le=200)
    content_type_boost: dict[str, float] = Field(
        default_factory=dict,
        description="Multiplicative prior over content types. Empty by "
                    "measurement: favouring recommendations over commentary "
                    "*cost* 0.105 MRR without reranking and changed nothing "
                    "with it, so the prior was removed rather than tuned.")


class SafetySettings(BaseModel):
    """Day 4 — thresholds that decide answer vs. refusal.

    Calibrated by `evaluation/gate_signal_test.py` on the 6-document corpus,
    over 22 in-scope and 14 out-of-scope queries (the latter taken from USPSTF
    topic titles, i.e. written by someone else):

        signal    AUC      in-scope min   out-of-scope max   overlap
        cosine    0.9935   0.726          0.744              yes
        rerank    1.0000   -0.786         -2.671             no  (gap 1.885)

    The cross-encoder reads query and passage together, so it judges relevance
    rather than embedding proximity — and it separates cleanly where cosine
    does not. The gate therefore uses the reranker score when reranking is on,
    and falls back to cosine when it is off.

    `min_top_rerank_score` sits at the midpoint of the observed gap rather than
    at its edge, so it is robust to a query scoring somewhat worse than any
    seen during calibration.
    """

    min_similarity: float = Field(
        0.55, ge=0.0, le=1.0,
        description="Cosine floor for a chunk to count as supporting evidence.")
    min_rerank_score: float = Field(
        -6.0, description="Cross-encoder logit floor; below this a hit is discarded.")
    min_supporting_chunks: int = Field(1, ge=1, le=10)
    min_top_similarity: float = Field(
        0.68, ge=0.0, le=1.0,
        description="Cosine floor for the best hit. Used as the gate only when "
                    "reranking is disabled; the distributions overlap, so it "
                    "cannot separate cleanly on its own.")
    min_top_rerank_score: float = Field(
        -1.7,
        description="Primary out-of-scope gate: the best cross-encoder score "
                    "must clear this. Midpoint of the measured separation gap.")
    require_in_domain: bool = Field(
        True,
        description="Reject questions whose subject belongs to another "
                    "specialty (cardiology, neurology, …). The corpus discusses "
                    "cardiovascular risk and heart failure, so retrieval "
                    "similarity alone does not reject them.")
    require_coverage: bool = Field(
        True,
        description="Require the retrieved evidence to provide the *kind* of "
                    "guidance asked for, not merely to mention the topic. "
                    "Refuses REFERRED_OUT and MENTIONED verdicts; see "
                    "cdss/coverage.py.")
    max_unsupported_claim_ratio: float = Field(
        0.34, ge=0.0, le=1.0,
        description="Share of answer sentences allowed to lack lexical support.")
    min_citation_coverage: float = Field(
        1.0, ge=0.0, le=1.0,
        description="Fraction of citations that must resolve to retrieved chunks.")
    refusal_message: str = (
        "The retrieved guideline evidence does not cover this question. "
        "I can only answer from the indexed guidelines; please consult the full "
        "guideline or a clinician."
    )


class GenerationSettings(BaseModel):
    """Day 3 — grounded generation.

    Note on determinism: `temperature` is rejected by Claude Opus 5 / Sonnet 5
    (HTTP 400), so it is not sent for those models. Determinism instead comes
    from a strict JSON schema, a fixed system prompt and a fixed evidence
    ordering. `temperature` below is honoured only by models that accept it.
    """

    model: str = "claude-opus-5"
    max_tokens: int = Field(4096, ge=256, le=64000)
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    temperature: float | None = Field(
        0.0, ge=0.0, le=1.0,
        description="Sent only to models that accept sampling parameters.")
    timeout_seconds: int = Field(120, ge=10, le=600)
    max_retries: int = Field(2, ge=0, le=5)
    max_evidence_chars: int = Field(16000, ge=1000,
                                    description="Cap on evidence packed into the prompt.")
    offline_mode: bool = Field(
        False,
        description="Skip the LLM and return an extractive answer built from the "
                    "retrieved chunks. Set automatically when no API key is present.")


class EvaluationSettings(BaseModel):
    """Day 4 — metric thresholds the benchmark is graded against."""

    k_values: list[int] = Field(default_factory=lambda: [1, 3, 5])
    min_precision_at_k: float = Field(0.60, ge=0.0, le=1.0)
    min_citation_accuracy: float = Field(0.90, ge=0.0, le=1.0)
    min_faithfulness: float = Field(0.80, ge=0.0, le=1.0)
    min_refusal_rate_out_of_scope: float = Field(0.90, ge=0.0, le=1.0)


class Settings(BaseModel):
    """Root configuration object."""

    paths: PathSettings = Field(default_factory=PathSettings)
    ingestion: IngestionSettings = Field(default_factory=IngestionSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    vector_store: VectorStoreSettings = Field(default_factory=VectorStoreSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    safety: SafetySettings = Field(default_factory=SafetySettings)
    generation: GenerationSettings = Field(default_factory=GenerationSettings)
    evaluation: EvaluationSettings = Field(default_factory=EvaluationSettings)
    log_level: str = "INFO"

    @classmethod
    def from_env(cls) -> "Settings":
        """Build settings, applying `CDSS_SECTION__FIELD` environment overrides."""
        overrides: dict[str, dict[str, str]] = {}
        flat: dict[str, str] = {}
        for key, raw in os.environ.items():
            if not key.startswith(ENV_PREFIX):
                continue
            path = key[len(ENV_PREFIX):].lower()
            if "__" in path:
                section, _, field = path.partition("__")
                overrides.setdefault(section, {})[field] = raw
            else:
                flat[path] = raw

        base = cls().model_dump()
        for section, fields in overrides.items():
            if section not in base or not isinstance(base[section], dict):
                continue
            for field, raw in fields.items():
                if field in base[section]:
                    base[section][field] = _coerce(base[section][field], raw)
        for field, raw in flat.items():
            if field in base and not isinstance(base[field], dict):
                base[field] = _coerce(base[field], raw)
        return cls(**base)

    def describe(self) -> dict:
        """Flat summary for run reports and the UI sidebar."""
        return {
            "embedding_model": self.embedding.model_name,
            "vector_backend": self.vector_store.backend,
            "chunk_target_chars": self.ingestion.target_chars,
            "chunk_overlap": self.ingestion.overlap_chars,
            "top_k": self.retrieval.top_k,
            "hybrid": self.retrieval.lexical_candidates > 0,
            "reranker": self.retrieval.reranker_model if self.retrieval.use_reranker else None,
            "generation_model": self.generation.model,
            "effort": self.generation.effort,
            "min_top_similarity": self.safety.min_top_similarity,
            "min_similarity": self.safety.min_similarity,
        }


def _coerce(current: object, raw: str):
    """Cast an environment string to the type of the existing default."""
    if isinstance(current, bool):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(current, int):
        return int(raw)
    if isinstance(current, float):
        return float(raw)
    if isinstance(current, list):
        return [item.strip() for item in raw.split(",") if item.strip()]
    if current is None or isinstance(current, str):
        return raw
    return raw


def load_dotenv(path: Path | None = None) -> list[str]:
    """Read KEY=value lines from a .env file into the environment.

    Kept dependency-free and non-overriding: a variable already set in the shell
    wins, so CI and Space secrets are never shadowed by a stale local file.
    Secrets belong in .env (git-ignored), never in tracked source.
    """
    path = path or (PROJECT_ROOT / ".env")
    loaded: list[str] = []
    if not path.exists():
        return loaded
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if key and key not in os.environ:
            os.environ[key] = value
            loaded.append(key)
    return loaded


def api_key_present() -> bool:
    """True when an Anthropic credential is available in the environment."""
    return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


load_dotenv()
SETTINGS = Settings.from_env()

if not api_key_present():
    # No credential: Day 3 falls back to extractive answers so the pipeline,
    # the safety layer and the evaluation suite all still run end to end.
    SETTINGS.generation.offline_mode = True
