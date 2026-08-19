"""Typed contracts passed between the four layers.

The generation layer's output schema is also the JSON Schema handed to Claude,
so the model cannot return a shape the safety layer is unable to audit.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

RefusalReason = Literal[
    "no_retrieval_hits",
    "low_similarity",
    "out_of_scope_topic",
    "out_of_domain",
    "referred_out",
    "topic_not_covered",
    "insufficient_supporting_chunks",
    "model_declared_insufficient",
    "unsupported_claims",
    "invalid_citations",
    "generation_error",
]


class Citation(BaseModel):
    """A pointer back into the source PDF. `page` is the printed PDF page."""

    document: str = Field(..., description="Document name or reference, e.g. 'NG28'.")
    section: str = Field(..., description="Section path or heading the text came from.")
    page: int = Field(..., ge=1, description="Page number in the source PDF.")
    chunk_id: str | None = Field(
        None, description="Chunk the citation resolves to; filled in by the verifier.")

    def render(self) -> str:
        return f"{self.document} — {self.section} (p.{self.page})"


class RetrievedChunk(BaseModel):
    """One evidence chunk with the scores that selected it."""

    chunk_id: str
    text: str
    doc_id: str
    doc_title: str
    ref: str
    section_title: str
    section_path: str = ""
    section_number: str = ""
    content_type: str = "other"
    page_start: int
    page_end: int
    citation: str
    source_url: str = ""
    dense_score: float | None = None
    lexical_score: float | None = None
    fused_score: float | None = None
    rerank_score: float | None = None
    final_score: float = 0.0
    rank: int = 0

    @property
    def pages(self) -> str:
        return (f"p.{self.page_start}" if self.page_start == self.page_end
                else f"pp.{self.page_start}-{self.page_end}")

    def as_citation(self) -> Citation:
        return Citation(document=self.ref, section=self.section_title,
                        page=self.page_start, chunk_id=self.chunk_id)


class RetrievalResult(BaseModel):
    """Everything the retrieval layer knows about one query."""

    query: str
    chunks: list[RetrievedChunk] = Field(default_factory=list)
    dense_hits: int = 0
    lexical_hits: int = 0
    reranked: bool = False
    top_score: float = 0.0
    top_rerank_score: float | None = Field(
        None, description="Best cross-encoder score; None when reranking is off. "
                          "Separates in-scope from out-of-scope better than cosine.")
    elapsed_ms: float = 0.0

    def supporting(self, min_score: float) -> list[RetrievedChunk]:
        return [c for c in self.chunks if c.final_score >= min_score]


class GroundedAnswer(BaseModel):
    """The structured object Claude is constrained to return."""

    status: Literal["ANSWERED", "INSUFFICIENT_EVIDENCE"] = Field(
        ..., description="INSUFFICIENT_EVIDENCE when the context does not "
                         "contain enough to answer safely.")
    clinical_recommendation: str = Field(
        "", description="Concise clinical guidance drawn only from the context. "
                        "Empty when status is INSUFFICIENT_EVIDENCE.")
    grounded_excerpts: list[str] = Field(
        default_factory=list,
        description="Verbatim quotes copied from the context that support the "
                    "recommendation. Never paraphrase here.")
    citations: list[Citation] = Field(
        default_factory=list,
        description="One entry per excerpt, in the same order.")
    confidence_score: float = Field(
        0.0, ge=0.0, le=1.0,
        description="Self-assessed certainty that the recommendation is fully "
                    "supported by the context.")
    missing_information: str = Field(
        "", description="What the context lacks. Required when status is "
                        "INSUFFICIENT_EVIDENCE.")


class SafetyAudit(BaseModel):
    """Verdict of the Day 4 guardrails on one answer."""

    passed: bool
    refusal_reason: RefusalReason | None = None
    retrieval_confidence: float = 0.0
    supporting_chunks: int = 0
    coverage_level: str = ""       # COVERED | PARTIALLY_COVERED | REFERRED_OUT | ...
    coverage_intent: str = ""      # what kind of guidance the query asked for
    coverage_explanation: str = ""
    referral_targets: list[str] = Field(default_factory=list)
    unsupported_sentences: list[str] = Field(default_factory=list)
    unsupported_ratio: float = 0.0
    citation_coverage: float = 0.0
    invalid_citations: list[str] = Field(default_factory=list)
    excerpt_verbatim_ratio: float = 0.0
    notes: list[str] = Field(default_factory=list)


class PipelineResponse(BaseModel):
    """What the app and the evaluation suite consume."""

    query: str
    answer: GroundedAnswer
    retrieval: RetrievalResult
    audit: SafetyAudit
    answered: bool
    display_text: str
    model: str
    offline: bool = False
    elapsed_ms: float = 0.0

    def citation_lines(self) -> list[str]:
        return [c.render() for c in self.answer.citations]


# The JSON Schema handed to the model. Derived from GroundedAnswer so the two
# can never drift, then tightened to satisfy the structured-output constraints
# (every object needs `required` and `additionalProperties: false`).
def grounded_answer_schema() -> dict:
    schema = GroundedAnswer.model_json_schema()
    schema.pop("$defs", None)
    schema["properties"]["citations"] = {
        "type": "array",
        "description": "One entry per excerpt, in the same order.",
        "items": {
            "type": "object",
            "properties": {
                "document": {"type": "string",
                             "description": "Document reference exactly as shown in the context."},
                "section": {"type": "string",
                            "description": "Section heading exactly as shown in the context."},
                "page": {"type": "integer",
                         "description": "Page number exactly as shown in the context."},
            },
            "required": ["document", "section", "page"],
            "additionalProperties": False,
        },
    }
    schema["required"] = ["status", "clinical_recommendation", "grounded_excerpts",
                          "citations", "confidence_score", "missing_information"]
    schema["additionalProperties"] = False
    return schema
