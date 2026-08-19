"""Day 3 — Grounded Generation & Citation Engine.

Retrieval -> strict grounding prompt -> schema-constrained answer -> safety audit.

Three mechanisms keep the answer tied to the guidelines:

* **Structured output.** The response is constrained to a JSON schema derived
  from `GroundedAnswer`, so the model cannot return prose without citations, and
  the refusal path (`status: INSUFFICIENT_EVIDENCE`) is a first-class value
  rather than a phrase we have to pattern-match.
* **Verbatim excerpts.** Every recommendation must be accompanied by quotes
  copied from the context, which the Day 4 guardrails check against the source.
* **Numbered evidence blocks.** Each block carries its document, section and
  page, so a citation is a copy of what is on screen, not a recollection.

Determinism note: `temperature` is rejected outright by Claude Opus 5 and
Sonnet 5, so it is not sent for those models (see `config.GenerationSettings`).
Determinism comes from the fixed system prompt, the fixed evidence ordering and
the JSON schema; `effort` controls reasoning depth instead.

Run:
    python day3_generation.py "When should metformin be offered?"
    python day3_generation.py --json "What is the HbA1c target on gliclazide?"
    python day3_generation.py --self-test
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

from cdss.logging_utils import configure_logging, get_logger, log_event
from cdss.safety import audit_answer, check_retrieval
from cdss.schemas import (Citation, GroundedAnswer, PipelineResponse,
                          RetrievalResult, grounded_answer_schema)
from config import SETTINGS, Settings, api_key_present
from day2_retrieval import HybridRetriever, get_retriever

log = get_logger("cdss.day3")

# Models that reject sampling parameters with HTTP 400.
NO_SAMPLING_MODELS = ("claude-opus-5", "claude-sonnet-5", "claude-fable-5",
                      "claude-mythos-5", "claude-opus-4-8", "claude-opus-4-7")

SYSTEM_PROMPT = """\
You are a clinical decision support assistant. You answer strictly and only from \
the guideline excerpts supplied in the CONTEXT of each request.

ABSOLUTE RULES
1. Use only the CONTEXT. You have no other medical knowledge for this task. If \
you know something from training that is not in the CONTEXT, you must not state it.
2. Never infer, extrapolate, generalise from one population to another, or fill \
gaps. A recommendation for adults with type 2 diabetes says nothing about \
children, pregnancy, or type 1 diabetes unless the CONTEXT says so.
3. Every clinical claim you make must be supported by a verbatim excerpt you \
quote from the CONTEXT, with the citation of the evidence block it came from.
4. Quote excerpts exactly, character for character, from the CONTEXT. Do not \
paraphrase, tidy, shorten with ellipses, or merge two blocks into one quote.
5. Citations must copy the Document, Section and Page shown on the evidence \
block you used. Do not construct, adjust, or guess any of the three.

REFUSAL PROTOCOL
Set status to "INSUFFICIENT_EVIDENCE", leave clinical_recommendation empty, and \
state what is missing in missing_information when any of these hold:
- The CONTEXT does not address the question.
- The CONTEXT is about a different population, condition, or setting.
- The CONTEXT is related but does not contain the specific value, threshold, \
drug, or step being asked for.
- Answering would require combining the CONTEXT with outside knowledge.
Refusing is always the correct answer when the evidence is not there. A refusal \
is never a failure; an unsupported answer is.

WHEN YOU CAN ANSWER
Set status to "ANSWERED". Write clinical_recommendation as concise clinical \
guidance in plain sentences, each traceable to a quoted excerpt. Include the \
guideline's own qualifiers (who it applies to, "consider" vs "offer", numeric \
thresholds and units) exactly as stated. Do not add caveats, safety-netting, or \
advice that is not in the CONTEXT. Set confidence_score to your assessment of \
how completely the CONTEXT supports the answer: 1.0 when the CONTEXT states it \
directly, lower when the support is partial.
"""

USER_TEMPLATE = """\
CONTEXT — guideline excerpts retrieved for this question:

{evidence}

QUESTION: {question}

Answer using only the CONTEXT above, following the rules and the refusal \
protocol in your instructions."""


class GenerationError(RuntimeError):
    """Raised when the model call fails or returns an unusable payload."""


# ---------------------------------------------------------------- evidence

def pack_evidence(retrieval: RetrievalResult, max_chars: int) -> str:
    """Render retrieved chunks as numbered, citable evidence blocks."""
    blocks: list[str] = []
    used = 0
    for hit in retrieval.chunks:
        text = " ".join(hit.text.split())
        block = (
            f"[Evidence {hit.rank}]\n"
            f"Document: {hit.ref} — {hit.doc_title}\n"
            f"Section: {hit.section_title or hit.section_path}\n"
            f"Page: {hit.page_start}\n"
            f"Text: {text}"
        )
        if used + len(block) > max_chars and blocks:
            log.warning("evidence truncated at %d blocks (%d char cap)",
                        len(blocks), max_chars)
            break
        blocks.append(block)
        used += len(block)
    return "\n\n".join(blocks) if blocks else "(no evidence retrieved)"


# -------------------------------------------------------------- generation

class GroundedGenerator:
    """Calls Claude with a strict grounding prompt and a JSON output schema."""

    def __init__(self, settings: Settings = SETTINGS):
        self.settings = settings
        self.cfg = settings.generation
        self.schema = grounded_answer_schema()
        self._client = None
        self.offline = self.cfg.offline_mode or not api_key_present()
        if self.offline:
            log.warning("offline mode: answers are extracted from the retrieved "
                        "chunks, not generated (set ANTHROPIC_API_KEY to enable "
                        "the generation layer)")

    @property
    def client(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise GenerationError(
                    "the `anthropic` package is required for generation") from exc
            self._client = anthropic.Anthropic(
                timeout=self.cfg.timeout_seconds, max_retries=self.cfg.max_retries)
        return self._client

    def _request_kwargs(self, evidence: str, question: str) -> dict:
        output_config: dict = {"effort": self.cfg.effort,
                               "format": {"type": "json_schema", "schema": self.schema}}
        kwargs: dict = {
            "model": self.cfg.model,
            "max_tokens": self.cfg.max_tokens,
            "system": SYSTEM_PROMPT,
            "output_config": output_config,
            "messages": [{"role": "user",
                          "content": USER_TEMPLATE.format(evidence=evidence,
                                                          question=question)}],
        }
        # Sampling parameters are a 400 on current models; send only where valid.
        accepts_sampling = not any(self.cfg.model.startswith(m) for m in NO_SAMPLING_MODELS)
        if accepts_sampling and self.cfg.temperature is not None:
            kwargs["temperature"] = self.cfg.temperature
        return kwargs

    def generate(self, question: str, retrieval: RetrievalResult) -> GroundedAnswer:
        """Produce a schema-valid answer for one question."""
        if not retrieval.chunks:
            return GroundedAnswer(
                status="INSUFFICIENT_EVIDENCE",
                missing_information="No guideline text was retrieved for this question.")

        evidence = pack_evidence(retrieval, self.cfg.max_evidence_chars)
        if self.offline:
            return self._extractive_answer(question, retrieval)

        started = time.perf_counter()
        try:
            import anthropic

            response = self.client.messages.create(**self._request_kwargs(evidence, question))
        except Exception as exc:  # network, auth, rate limit, 400 on a bad schema
            raise GenerationError(f"model call failed: {type(exc).__name__}: {exc}") from exc

        if getattr(response, "stop_reason", None) == "refusal":
            details = getattr(response, "stop_details", None)
            raise GenerationError(
                f"model declined the request (category="
                f"{getattr(details, 'category', 'unknown')})")

        text = next((b.text for b in response.content if b.type == "text"), "")
        if not text.strip():
            raise GenerationError("model returned no text block")

        try:
            answer = GroundedAnswer.model_validate_json(text)
        except Exception as exc:
            raise GenerationError(f"response did not match the answer schema: {exc}") from exc

        log_event(log, "generation complete", model=self.cfg.model,
                  status=answer.status, citations=len(answer.citations),
                  excerpts=len(answer.grounded_excerpts),
                  confidence=answer.confidence_score,
                  input_tokens=getattr(response.usage, "input_tokens", None),
                  output_tokens=getattr(response.usage, "output_tokens", None),
                  elapsed_ms=round((time.perf_counter() - started) * 1000, 1))
        return answer

    def _extractive_answer(self, question: str, retrieval: RetrievalResult) -> GroundedAnswer:
        """No-API fallback: quote the top evidence instead of generating prose.

        This keeps the retrieval, citation and safety layers demonstrable
        without a key. It never composes new sentences, so it cannot
        hallucinate — but it also does not synthesise, and says so.
        """
        ok, _, _ = check_retrieval(retrieval, self.settings)
        if not ok:
            return GroundedAnswer(
                status="INSUFFICIENT_EVIDENCE",
                missing_information="Retrieved guideline text is not close enough "
                                    "to the question to answer from.")

        top = retrieval.chunks[:2]
        excerpts = [" ".join(hit.text.split())[:600] for hit in top]
        # The recommendation is the top excerpt itself, unaltered — so the
        # guardrails still audit it and it passes by construction rather than by
        # exemption. The mode is declared in missing_information.
        return GroundedAnswer(
            status="ANSWERED",
            clinical_recommendation=excerpts[0],
            grounded_excerpts=excerpts,
            citations=[hit.as_citation() for hit in top],
            confidence_score=round(min(1.0, retrieval.top_score), 2),
            missing_information="Offline extractive mode: this is the retrieved "
                                "guideline text verbatim, not a generated answer.",
        )


# ------------------------------------------------------------- end to end

def render_answer(answer: GroundedAnswer, audit, settings: Settings) -> str:
    """Human-readable output: recommendation, evidence, then citations."""
    if not audit.passed:
        lines = [settings.safety.refusal_message]
        if answer.missing_information:
            lines.append(f"\nWhat is missing: {answer.missing_information}")
        lines.append(f"\n[refusal reason: {audit.refusal_reason}; "
                     f"retrieval confidence {audit.retrieval_confidence:.3f}]")
        return "\n".join(lines)

    lines = ["RECOMMENDATION", answer.clinical_recommendation, ""]
    if answer.grounded_excerpts:
        lines.append("SUPPORTING EVIDENCE")
        for excerpt, citation in zip(answer.grounded_excerpts,
                                     answer.citations + [None] * len(answer.grounded_excerpts)):
            lines.append(f'  "{excerpt}"')
            if citation is not None:
                lines.append(f"    — {citation.render()}")
            lines.append("")
    lines.append("CITATIONS")
    lines += [f"  [{i}] {c.render()}" for i, c in enumerate(answer.citations, 1)]
    lines.append(f"\nConfidence: {answer.confidence_score:.2f} | "
                 f"retrieval {audit.retrieval_confidence:.3f} | "
                 f"citations resolved {audit.citation_coverage:.0%}")
    return "\n".join(lines)


def answer_question(question: str, *, retriever: HybridRetriever | None = None,
                    generator: GroundedGenerator | None = None,
                    settings: Settings = SETTINGS,
                    top_k: int | None = None) -> PipelineResponse:
    """Full RAG pipeline: retrieve -> generate -> audit -> render."""
    started = time.perf_counter()
    retriever = retriever or get_retriever()
    generator = generator or GroundedGenerator(settings)

    # The retriever may be a cached instance built from global settings, so the
    # per-request document filter is passed explicitly rather than read from it.
    retrieval = retriever.retrieve(question, top_k, doc_ids=settings.retrieval.doc_ids)

    # Cheap gate first: a query with no close evidence never reaches the model.
    ok, reason, _ = check_retrieval(retrieval, settings)
    if not ok:
        answer = GroundedAnswer(
            status="INSUFFICIENT_EVIDENCE",
            missing_information="No sufficiently relevant guideline text was "
                                "retrieved for this question.")
        log_event(log, "short-circuited before generation", reason=reason,
                  top_score=retrieval.top_score)
    else:
        try:
            answer = generator.generate(question, retrieval)
        except GenerationError as exc:
            log.error("generation failed: %s", exc)
            audit = audit_answer(
                GroundedAnswer(status="INSUFFICIENT_EVIDENCE",
                               missing_information=str(exc)), retrieval, settings)
            audit.passed = False
            audit.refusal_reason = "generation_error"
            audit.notes.append(str(exc))
            return PipelineResponse(
                query=question,
                answer=GroundedAnswer(status="INSUFFICIENT_EVIDENCE",
                                      missing_information=str(exc)),
                retrieval=retrieval, audit=audit, answered=False,
                display_text=f"{settings.safety.refusal_message}\n\n[generation error: {exc}]",
                model=settings.generation.model, offline=generator.offline,
                elapsed_ms=(time.perf_counter() - started) * 1000)

    audit = audit_answer(answer, retrieval, settings)
    return PipelineResponse(
        query=question,
        answer=answer,
        retrieval=retrieval,
        audit=audit,
        answered=audit.passed,
        display_text=render_answer(answer, audit, settings),
        model=settings.generation.model,
        offline=generator.offline,
        elapsed_ms=(time.perf_counter() - started) * 1000,
    )


# ----------------------------------------------------------------- self-test

SELF_TEST_CASES = [
    ("How often should HbA1c be measured in adults with type 1 diabetes?", True),
    ("What is the first-line drug treatment for type 2 diabetes?", True),
    ("What is the recommended treatment for a fractured femur?", False),
]


def self_test(settings: Settings = SETTINGS) -> dict:
    """In-scope questions must answer; an out-of-scope one must refuse."""
    retriever = get_retriever()
    generator = GroundedGenerator(settings)
    checks = []
    for question, should_answer in SELF_TEST_CASES:
        response = answer_question(question, retriever=retriever,
                                   generator=generator, settings=settings)
        ok = response.answered == should_answer
        checks.append({
            "question": question,
            "expected_answer": should_answer,
            "answered": response.answered,
            "passed": ok,
            "refusal_reason": response.audit.refusal_reason,
            "citations": [c.render() for c in response.answer.citations],
            "retrieval_confidence": response.audit.retrieval_confidence,
        })
        log.info("%-4s expect_answer=%-5s got=%-5s  %s",
                 "PASS" if ok else "FAIL", should_answer, response.answered, question[:60])
    return {"passed": all(c["passed"] for c in checks),
            "offline": generator.offline, "checks": checks}


# ----------------------------------------------------------------------- CLI

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="*")
    parser.add_argument("--k", type=int, default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"],
                        default=None)
    parser.add_argument("--show-evidence", action="store_true",
                        help="print the retrieved chunks before the answer")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--offline", action="store_true",
                        help="force extractive mode (no model call)")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    settings = SETTINGS.model_copy(deep=True)
    if args.model:
        settings.generation.model = args.model
    if args.effort:
        settings.generation.effort = args.effort
    if args.offline:
        settings.generation.offline_mode = True
    configure_logging(settings.paths.log_dir, settings.log_level)

    try:
        if args.self_test:
            result = self_test(settings)
            print(json.dumps(result, indent=2))
            return 0 if result["passed"] else 1

        question = " ".join(args.question).strip()
        if not question:
            parser.error("give a question, or use --self-test")

        retriever = HybridRetriever(settings)
        if args.show_evidence:
            print(retriever.explain_retrieval(question, args.k))
            print("=" * 100)

        response = answer_question(question, retriever=retriever,
                                   generator=GroundedGenerator(settings),
                                   settings=settings, top_k=args.k)
        if args.json:
            print(response.model_dump_json(indent=2))
        else:
            print(response.display_text)
            if response.offline:
                print("\n[offline extractive mode — set ANTHROPIC_API_KEY for "
                      "generated answers]")
    except Exception:
        log.exception("pipeline failed")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
