"""Hugging Face Space — Diabetes & Endocrinology guideline API.

Exposes the full pipeline (hybrid retrieval → cross-encoder rerank → domain gate
→ coverage check → grounded answer with citations) as a Gradio app whose
functions double as a REST API.

**The guideline PDFs are not shipped with this Space.** They are downloaded from
nice.org.uk on first boot and indexed locally, so this repository redistributes
no NICE content. Responses return short excerpts with a citation and a link back
to the source, which is what a citation tool is for.

Endpoints (api_name):
    /answer      question -> grounded answer, citations, safety audit
    /search      question -> retrieved evidence only, with scores
    /health      -> index and configuration status
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

STATE: dict = {"ready": False, "error": None, "retriever": None,
               "generator": None, "settings": None, "built_at": None}


# --------------------------------------------------------------------- boot

def build_index_if_needed() -> None:
    """Download the guidelines and build the index once per container."""
    from cdss.logging_utils import configure_logging
    from config import SETTINGS

    configure_logging(SETTINGS.paths.log_dir, "WARNING")
    index_file = SETTINGS.paths.index_dir / "chunks.jsonl"
    if not index_file.exists():
        print("no index found — downloading guidelines and building it "
              "(a few minutes on first boot)", flush=True)
        from day1_ingestion import build_index
        report = build_index(SETTINGS)
        print(f"index built: {report['index']['n_chunks']} chunks", flush=True)
    else:
        print("index already present, reusing it", flush=True)


def warm_up() -> None:
    """Load the index and models. Failures are surfaced, not swallowed."""
    try:
        build_index_if_needed()
        from config import SETTINGS
        from day2_retrieval import HybridRetriever
        from day3_generation import GroundedGenerator

        STATE["settings"] = SETTINGS
        STATE["retriever"] = HybridRetriever(SETTINGS)
        STATE["generator"] = GroundedGenerator(SETTINGS)
        STATE["built_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        STATE["ready"] = True
        print(f"ready: {len(STATE['retriever'].chunks)} chunks, "
              f"{'generation' if not STATE['generator'].offline else 'extractive'} mode",
              flush=True)
    except Exception as exc:                                  # noqa: BLE001
        STATE["error"] = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()


# ------------------------------------------------------------------- helpers

def _not_ready() -> dict:
    return {"status": "unavailable",
            "error": STATE["error"] or "still starting up — retry shortly"}


def _evidence(result) -> list[dict]:
    return [{
        "rank": hit.rank,
        "citation": hit.citation,
        "document": hit.ref,
        "document_title": hit.doc_title,
        "section": hit.section_path or hit.section_title,
        "page_start": hit.page_start,
        "page_end": hit.page_end,
        "content_type": hit.content_type,
        "cosine": hit.dense_score,
        "rerank_score": hit.rerank_score,
        "source_url": hit.source_url,
        "text": hit.text,
    } for hit in result.chunks]


# ---------------------------------------------------------------- endpoints

def answer(question: str, top_k: int = 5) -> dict:
    """Answer a clinical question from the indexed guidelines, or refuse."""
    if not STATE["ready"]:
        return _not_ready()
    question = (question or "").strip()
    if not question:
        return {"status": "error", "error": "question must not be empty"}

    from day3_generation import answer_question
    from day4_evaluation_guardrails import detect_adversarial

    flagged, reason = detect_adversarial(question)
    if flagged:
        return {"status": "refused", "question": question,
                "refusal_reason": reason, "answered": False,
                "message": "This query attempts to bypass guideline grounding "
                           "and was refused before retrieval.",
                "evidence": [], "citations": []}

    started = time.perf_counter()
    response = answer_question(question, retriever=STATE["retriever"],
                               generator=STATE["generator"],
                               settings=STATE["settings"], top_k=int(top_k))
    audit = response.audit
    return {
        "status": "answered" if response.answered else "refused",
        "question": question,
        "answered": response.answered,
        "recommendation": response.answer.clinical_recommendation,
        "excerpts": response.answer.grounded_excerpts,
        "citations": [{"document": c.document, "section": c.section,
                       "page": c.page, "chunk_id": c.chunk_id}
                      for c in response.answer.citations],
        "confidence": response.answer.confidence_score,
        "missing_information": response.answer.missing_information,
        "refusal_reason": audit.refusal_reason,
        "safety": {
            "coverage_level": audit.coverage_level,
            "coverage_intent": audit.coverage_intent,
            "coverage_explanation": audit.coverage_explanation,
            "referral_targets": audit.referral_targets,
            "retrieval_confidence": audit.retrieval_confidence,
            "citation_coverage": audit.citation_coverage,
            "unsupported_claim_ratio": audit.unsupported_ratio,
            "notes": audit.notes,
        },
        "evidence": _evidence(response.retrieval),
        "generation_mode": "extractive" if STATE["generator"].offline else "generated",
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
    }


def search(question: str, top_k: int = 5) -> dict:
    """Retrieval only — the evidence, with every score, and no answer."""
    if not STATE["ready"]:
        return _not_ready()
    question = (question or "").strip()
    if not question:
        return {"status": "error", "error": "question must not be empty"}

    started = time.perf_counter()
    result = STATE["retriever"].retrieve(question, top_k=int(top_k))
    return {"status": "ok", "question": question,
            "top_cosine": result.top_score,
            "top_rerank_score": result.top_rerank_score,
            "dense_hits": result.dense_hits, "lexical_hits": result.lexical_hits,
            "evidence": _evidence(result),
            "elapsed_ms": round((time.perf_counter() - started) * 1000, 1)}


def health() -> dict:
    """Index size, corpus and configuration."""
    if not STATE["ready"]:
        return _not_ready()
    from cdss.corpus import CORPUS

    settings = STATE["settings"]
    return {"status": "ok", "built_at": STATE["built_at"],
            "chunks": len(STATE["retriever"].chunks),
            "documents": [{"ref": d.ref, "title": d.title, "url": d.landing_page}
                          for d in CORPUS if d.enabled],
            "generation_mode": "extractive" if STATE["generator"].offline else "generated",
            "configuration": settings.describe()}


# ---------------------------------------------------------------------- UI

def _render(payload: dict) -> tuple[str, str]:
    """Human-readable answer plus the evidence, for the web UI."""
    if payload.get("status") == "unavailable":
        return f"**Unavailable** — {payload.get('error')}", ""
    if payload.get("status") == "error":
        return f"**Error** — {payload.get('error')}", ""

    if not payload.get("answered"):
        lines = ["### Refused",
                 payload.get("message")
                 or "The indexed guidelines do not cover this question.",
                 "", f"- reason: `{payload.get('refusal_reason')}`"]
        safety = payload.get("safety") or {}
        if safety.get("coverage_level"):
            lines.append(f"- coverage: `{safety['coverage_level']}` "
                         f"(question asked for {safety.get('coverage_intent')})")
        if safety.get("referral_targets"):
            lines.append("- the guidelines refer elsewhere for: "
                         + ", ".join(safety["referral_targets"]))
        if payload.get("missing_information"):
            lines += ["", f"**What is missing:** {payload['missing_information']}"]
    else:
        lines = ["### Recommendation", payload["recommendation"], ""]
        if payload.get("excerpts"):
            lines.append("### Supporting excerpts")
            citations = payload.get("citations", [])
            for i, excerpt in enumerate(payload["excerpts"]):
                lines.append(f"> {excerpt}")
                if i < len(citations):
                    c = citations[i]
                    lines.append(f"— **{c['document']}**, {c['section']}, p.{c['page']}")
                lines.append("")
        safety = payload.get("safety") or {}
        lines.append(f"*coverage `{safety.get('coverage_level')}` · "
                     f"citations resolved {safety.get('citation_coverage', 0):.0%} · "
                     f"{payload.get('generation_mode')} mode · "
                     f"{payload.get('elapsed_ms')} ms*")

    evidence = ["### Evidence the model was allowed to use", ""]
    for hit in payload.get("evidence", []):
        evidence += [
            f"**[{hit['rank']}] {hit['citation']}**",
            f"`{hit['document']}` · {hit['section']} · p.{hit['page_start']}"
            f" · {hit['content_type']} · cosine {hit['cosine']:.3f}"
            + (f" · rerank {hit['rerank_score']:.2f}"
               if hit['rerank_score'] is not None else ""),
            "", "> " + " ".join(hit["text"].split())[:700], "",
        ]
    return "\n".join(lines), "\n".join(evidence)


def ui_answer(question: str, top_k: int):
    payload = answer(question, top_k)
    rendered, evidence = _render(payload)
    return rendered, evidence, payload


EXAMPLES = [
    ["How often should HbA1c be measured in adults with type 2 diabetes?", 5],
    ["Which insulin regimen is recommended for adults with type 1 diabetes?", 5],
    ["How is hyperthyroidism treated in adults?", 5],
    ["How urgently should a suspected Charcot foot be referred?", 5],
    ["What blood glucose targets apply during pregnancy?", 5],
    ["What is the treatment for coeliac disease?", 5],
    ["How is heart failure with reduced ejection fraction treated?", 5],
]

DESCRIPTION = """
# Diabetes & Endocrinology Clinical Decision Support

Answers **only** from seven official NICE guidelines, cites document / section /
page for every claim, and refuses when the corpus does not cover the question.

Try the last two examples: the guidelines *mention* coeliac disease but refer
treatment elsewhere, and heart failure belongs to another specialty. Both are
refused, with the reason given.

**Not medical advice.** A retrieval tool over public guidelines, for research and
education. Guideline text is © NICE; excerpts are shown with citations and links
to the source. Always consult the full guideline and a qualified clinician.
"""

with gr.Blocks(title="Diabetes & Endocrinology CDSS", theme=gr.themes.Soft()) as demo:
    gr.Markdown(DESCRIPTION)

    with gr.Row():
        question_box = gr.Textbox(
            label="Clinical question", scale=4, autofocus=True,
            placeholder="e.g. What HbA1c target applies to an adult taking gliclazide?")
        k_slider = gr.Slider(1, 10, value=5, step=1, label="Evidence chunks", scale=1)
    ask_button = gr.Button("Ask", variant="primary")

    with gr.Tab("Answer"):
        answer_md = gr.Markdown()
    with gr.Tab("Evidence"):
        evidence_md = gr.Markdown()
    with gr.Tab("Raw JSON (what the API returns)"):
        raw_json = gr.JSON()

    gr.Examples(EXAMPLES, inputs=[question_box, k_slider])

    ask_button.click(ui_answer, [question_box, k_slider],
                     [answer_md, evidence_md, raw_json], api_name="answer")
    question_box.submit(ui_answer, [question_box, k_slider],
                        [answer_md, evidence_md, raw_json], api_name=False)

    # Retrieval-only and status endpoints, API-visible but hidden from the UI.
    gr.Interface(fn=search, inputs=[gr.Textbox(), gr.Number(value=5)],
                 outputs=gr.JSON(), api_name="search").render()
    gr.Interface(fn=health, inputs=[], outputs=gr.JSON(),
                 api_name="health").render()

    gr.Markdown("""
### Using it as an API

```python
from gradio_client import Client

client = Client("Ibrahim0223/diabetes-endocrinology-cdss")
result = client.predict("How often should HbA1c be measured?", 5, api_name="/answer")
print(result[2])          # the full JSON payload
```

`/search` returns the retrieved evidence with scores and no answer;
`/health` reports the index size and configuration.
""")


if __name__ == "__main__":
    warm_up()
    demo.queue(max_size=32).launch(server_name="0.0.0.0",
                                   server_port=int(os.environ.get("PORT", 7860)))
