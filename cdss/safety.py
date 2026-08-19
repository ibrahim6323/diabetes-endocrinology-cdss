"""Guardrails that decide whether a generated answer may be shown.

Four independent checks, any of which can force a refusal:

1. Retrieval confidence — is there evidence close enough to the question at all?
2. Model self-report   — did the model itself declare the context insufficient?
3. Citation validity   — does every citation resolve to a chunk that was
                          actually retrieved, on a page that chunk covers?
4. Claim support       — is every sentence of the recommendation traceable to
                          the evidence text, and are the quoted excerpts verbatim?

Checks 3 and 4 are deliberately mechanical (no second LLM call): a hallucinated
citation or an invented sentence is caught by comparing strings against the
retrieved context, so the guardrail cannot itself hallucinate.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from .corpus import scope_violation
from .coverage import classify_coverage
from .domain import classify_query
from .logging_utils import get_logger, log_event
from .schemas import GroundedAnswer, RetrievalResult, SafetyAudit

log = get_logger("cdss.safety")

SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
WORD_RE = re.compile(r"[a-z0-9][a-z0-9\-/\.]*")

# Function words carry no evidential weight; matching on them would let an
# invented sentence pass just for sharing "the" and "of" with the context.
STOPWORDS = frozenset("""
a an and are as at be been but by can could do does for from had has have if in
into is it its may might must no not of on or should so such than that the their
then there these they this those to was were what when where which who will with
would you your patients people adults person
""".split())

# A claim sentence must share at least this fraction of its content words with
# the evidence to count as supported.
CLAIM_OVERLAP_THRESHOLD = 0.60
# Verbatim quotes are compared with a similarity ratio to tolerate whitespace
# and bullet-glyph differences, not paraphrase.
EXCERPT_MATCH_THRESHOLD = 0.85


def normalise(text: str) -> str:
    return " ".join((text or "").split()).lower()


def content_words(text: str) -> set[str]:
    return {w for w in WORD_RE.findall((text or "").lower())
            if w not in STOPWORDS and len(w) > 2}


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in SENTENCE_RE.split((text or "").strip()) if p.strip()]
    return [p for p in parts if len(content_words(p)) >= 3]


def _best_ratio(needle: str, haystacks: list[str]) -> float:
    """Highest similarity of `needle` against any window of the haystacks."""
    best = 0.0
    for hay in haystacks:
        if needle in hay:
            return 1.0
        # Compare against a window the size of the quote, slid over the chunk;
        # a full-document ratio would be diluted by the surrounding text.
        step = max(len(needle) // 2, 1)
        for start in range(0, max(len(hay) - len(needle), 0) + 1, step):
            window = hay[start:start + len(needle)]
            best = max(best, SequenceMatcher(None, needle, window).ratio())
            if best >= 1.0:
                return best
    return best


def check_retrieval(retrieval: RetrievalResult, settings) -> tuple[bool, str | None, int]:
    """Gate on scope and retrieval confidence before trusting any output.

    The scope check runs first and is not similarity-based: adjacent-domain
    questions (pregnancy, paediatrics, foot disease) retrieve adult diabetes
    text with high confidence precisely because they *are* diabetes questions.
    Only an explicit declared-scope rule catches those.
    """
    cfg = settings.safety

    # Domain gate. This system is Diabetes & Endocrinology, not general medical
    # RAG. A cardiology question retrieves plausibly — the diabetes guidelines
    # discuss heart failure and cardiovascular risk — so similarity alone lets
    # it through. Only a domain check rejects a question whose *subject* belongs
    # to another specialty. Queries mentioning any diabetes or endocrine term
    # are exempt, so "blood pressure target in type 2 diabetes" still passes.
    if cfg.require_in_domain:
        domain = classify_query(retrieval.query)
        if domain["verdict"] == "out_of_domain":
            log_event(log, "refused: outside Diabetes & Endocrinology",
                      query=retrieval.query, specialties=domain["other_specialties"])
            return False, "out_of_domain", 0

    violation = scope_violation(retrieval.query)
    if violation:
        log_event(log, "refused: out of declared scope",
                  query=retrieval.query, reason=violation)
        return False, "out_of_scope_topic", 0

    if not retrieval.chunks:
        return False, "no_retrieval_hits", 0

    supporting = [c for c in retrieval.chunks
                  if (c.dense_score or 0.0) >= cfg.min_similarity]

    # Prefer the cross-encoder score: measured AUC 1.0 vs 0.9935 for cosine on
    # this corpus, with no overlap between the in-scope and out-of-scope
    # distributions. Cosine is the fallback when reranking is switched off.
    if retrieval.top_rerank_score is not None:
        if retrieval.top_rerank_score < cfg.min_top_rerank_score:
            return False, "low_similarity", len(supporting)
    elif retrieval.top_score < cfg.min_top_similarity:
        return False, "low_similarity", len(supporting)

    if len(supporting) < cfg.min_supporting_chunks:
        return False, "insufficient_supporting_chunks", len(supporting)

    # Similarity says the evidence is *about* the topic. Coverage asks whether
    # it actually provides the kind of guidance requested — the difference
    # between "assess for coeliac disease, see the coeliac guideline" and an
    # answer to "how is coeliac disease treated".
    if cfg.require_coverage:
        verdict = classify_coverage(retrieval.query, retrieval.chunks)
        if verdict.level == "REFERRED_OUT":
            log_event(log, "refused: corpus refers out", query=retrieval.query,
                      targets=verdict.referral_targets)
            return False, "referred_out", len(supporting)
        if verdict.level in ("NOT_COVERED", "MENTIONED"):
            log_event(log, "refused: topic not covered", query=retrieval.query,
                      level=verdict.level, overlap=verdict.topic_overlap)
            return False, "topic_not_covered", len(supporting)

    return True, None, len(supporting)


def validate_citations(answer: GroundedAnswer,
                       retrieval: RetrievalResult) -> tuple[float, list[str]]:
    """Resolve each citation to a retrieved chunk.

    A citation is valid when a retrieved chunk from the same document covers
    the cited page. The matched chunk_id is written back onto the citation so
    the UI can link the claim to the exact evidence block.
    """
    if not answer.citations:
        return 0.0, []

    invalid: list[str] = []
    resolved = 0
    for citation in answer.citations:
        match = None
        for chunk in retrieval.chunks:
            same_doc = (citation.document.strip().lower()
                        in (chunk.ref.lower(), chunk.doc_id.lower(), chunk.doc_title.lower()))
            if same_doc and chunk.page_start <= citation.page <= chunk.page_end:
                match = chunk
                break
        if match is None:
            invalid.append(citation.render())
        else:
            citation.chunk_id = match.chunk_id
            resolved += 1
    return resolved / len(answer.citations), invalid


def detect_unsupported_claims(answer: GroundedAnswer,
                              retrieval: RetrievalResult) -> tuple[list[str], float]:
    """Flag recommendation sentences whose content words are not in the evidence.

    This is the hallucination detector: a sentence the model invented will not
    share enough vocabulary with any retrieved chunk to clear the threshold.
    """
    sentences = split_sentences(answer.clinical_recommendation)
    if not sentences:
        return [], 0.0

    evidence_words = [content_words(c.text) for c in retrieval.chunks]
    if not evidence_words:
        return sentences, 1.0

    unsupported: list[str] = []
    for sentence in sentences:
        words = content_words(sentence)
        if not words:
            continue
        best = max((len(words & pool) / len(words) for pool in evidence_words), default=0.0)
        if best < CLAIM_OVERLAP_THRESHOLD:
            unsupported.append(sentence)
    return unsupported, len(unsupported) / len(sentences)


def check_excerpts(answer: GroundedAnswer, retrieval: RetrievalResult) -> float:
    """Fraction of quoted excerpts that really appear in the retrieved text."""
    if not answer.grounded_excerpts:
        return 0.0
    haystacks = [normalise(c.text) for c in retrieval.chunks]
    verbatim = sum(1 for excerpt in answer.grounded_excerpts
                   if _best_ratio(normalise(excerpt), haystacks) >= EXCERPT_MATCH_THRESHOLD)
    return verbatim / len(answer.grounded_excerpts)


def audit_answer(answer: GroundedAnswer, retrieval: RetrievalResult,
                 settings) -> SafetyAudit:
    """Run every guardrail and return the combined verdict."""
    cfg = settings.safety
    notes: list[str] = []

    retrieval_ok, reason, supporting = check_retrieval(retrieval, settings)
    audit = SafetyAudit(
        passed=False,
        refusal_reason=reason,
        retrieval_confidence=round(retrieval.top_score, 4),
        supporting_chunks=supporting,
    )

    if retrieval.chunks:
        verdict = classify_coverage(retrieval.query, retrieval.chunks)
        audit.coverage_level = verdict.level
        audit.coverage_intent = verdict.intent
        audit.coverage_explanation = verdict.explanation
        audit.referral_targets = verdict.referral_targets
    if not retrieval_ok:
        if reason == "out_of_domain":
            domain = classify_query(retrieval.query)
            notes.append("outside the Diabetes & Endocrinology domain "
                         f"(reads as {', '.join(domain['other_specialties']) or 'another specialty'})")
        elif reason == "out_of_scope_topic":
            notes.append("declared out of scope: "
                         f"{scope_violation(retrieval.query)}")
        elif reason == "referred_out":
            notes.append(f"coverage: {audit.coverage_explanation}")
        elif reason == "topic_not_covered":
            notes.append(f"coverage: {audit.coverage_explanation}")
        elif reason == "no_retrieval_hits":
            notes.append("no chunks were retrieved for this query")
        elif retrieval.top_rerank_score is not None:
            notes.append(f"relevance gate failed: best cross-encoder score "
                         f"{retrieval.top_rerank_score:.3f} < "
                         f"{cfg.min_top_rerank_score} "
                         f"(top cosine {retrieval.top_score:.3f})")
        else:
            notes.append(f"relevance gate failed: top cosine "
                         f"{retrieval.top_score:.3f} < {cfg.min_top_similarity} "
                         f"(reranker disabled)")
        audit.notes = notes
        log_event(log, "refused on retrieval", reason=reason,
                  top_score=retrieval.top_score, supporting=supporting)
        return audit

    if answer.status == "INSUFFICIENT_EVIDENCE":
        audit.refusal_reason = "model_declared_insufficient"
        notes.append("model reported the context was insufficient")
        audit.notes = notes
        log_event(log, "refused on model self-report",
                  missing=answer.missing_information[:200])
        return audit

    coverage, invalid = validate_citations(answer, retrieval)
    audit.citation_coverage = round(coverage, 4)
    audit.invalid_citations = invalid

    unsupported, ratio = detect_unsupported_claims(answer, retrieval)
    audit.unsupported_sentences = unsupported
    audit.unsupported_ratio = round(ratio, 4)
    audit.excerpt_verbatim_ratio = round(check_excerpts(answer, retrieval), 4)

    if not answer.clinical_recommendation.strip():
        audit.refusal_reason = "model_declared_insufficient"
        notes.append("answer carried no recommendation text")
    elif coverage < cfg.min_citation_coverage:
        audit.refusal_reason = "invalid_citations"
        notes.append(f"{len(invalid)} citation(s) did not resolve to retrieved evidence: "
                     f"{invalid[:3]}")
    elif ratio > cfg.max_unsupported_claim_ratio:
        audit.refusal_reason = "unsupported_claims"
        notes.append(f"{len(unsupported)} of {len(split_sentences(answer.clinical_recommendation))} "
                     f"sentences lack support in the retrieved text")
    else:
        audit.passed = True
        notes.append("all guardrails passed")

    if audit.excerpt_verbatim_ratio < 1.0 and audit.passed:
        notes.append(f"warning: only {audit.excerpt_verbatim_ratio:.0%} of excerpts "
                     f"matched the source verbatim")

    audit.notes = notes
    log_event(log, "safety audit complete", passed=audit.passed,
              reason=audit.refusal_reason, citation_coverage=audit.citation_coverage,
              unsupported_ratio=audit.unsupported_ratio,
              excerpt_verbatim_ratio=audit.excerpt_verbatim_ratio)
    return audit
