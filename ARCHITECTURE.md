# Architecture

A high-precision **Diabetes & Endocrinology** RAG system. Not a general medical
RAG: anything outside that domain is something the system must recognise it
cannot answer.

```
                         ┌────────────────────────────────────┐
                         │             config.py              │
                         │  every hyperparameter, one object  │
                         └──────────────────┬─────────────────┘
                                            │ SETTINGS
   ┌──────────────────┐  ┌──────────────────▼───┐  ┌──────────────────┐  ┌──────────────────┐
   │ 1. INGESTION     │  │ 2. RETRIEVAL         │  │ 3. GENERATION    │  │ 4. SAFETY + EVAL │
   │ day1_ingestion   │─▶│ day2_retrieval       │─▶│ day3_generation  │─▶│ day4_evaluation_ │
   │                  │  │                      │  │                  │  │    guardrails    │
   │ PDF outline      │  │ dense (Chroma)       │  │ strict prompt    │  │ injection screen │
   │ → sections       │  │ + BM25 lexical       │  │ JSON schema out  │  │ relevance gate   │
   │ → chunks + pages │  │ → RRF fusion         │  │ verbatim quotes  │  │ COVERAGE check   │
   │ → embeddings     │  │ → cross-encoder      │  │ refusal protocol │  │ citation check   │
   │ → vector DB      │  │ → explainable scores │  │ → GroundedAnswer │  │ claim support    │
   └──────────────────┘  └──────────────────────┘  └──────────────────┘  └──────────────────┘
                                            │
                         ┌──────────────────▼─────────────────┐
                         │ 5. day5_app.py — Streamlit console │
                         └────────────────────────────────────┘
```

## File map

| Path | Role |
|---|---|
| `config.py` | Pydantic settings: chunking, embeddings, retrieval, thresholds, generation, evaluation. `CDSS_SECTION__FIELD` env overrides. |
| `day1_ingestion.py` … `day5_app.py` | The five layer entry points. Each takes `--help`; days 1–3 have `--self-test`. |
| `cdss/corpus.py` | Which PDFs are in scope, their licences, and self-maintaining topic rules. |
| `cdss/domain.py` | Diabetes & Endocrinology vocabulary; document and query domain classification. |
| `cdss/parse.py` | Outline-driven extraction, header/footer cleaning, section location. |
| `cdss/chunk.py` | Section-aware chunking, page ranges, pre-rendered citations. |
| `cdss/coverage.py` | **Coverage ≠ Mention** — the classifier described below. |
| `cdss/safety.py` | Runtime guardrails shared by generation and evaluation. |
| `cdss/audit.py` | Corpus data-quality audit (duplicates, junk, broken text). |
| `cdss/resolve.py` | Resolves a NICE guidance ref to its PDF URL for corpus changes. |
| `evaluation/datasets.py` | Four splits with disjoint provenance. |
| `evaluation/leakage_audit.py` | Structural leakage checks. |
| `evaluation/run_eval.py` | Held-out evaluation with categorised error analysis. |
| `experiments/` | Experiment runner, suites, `results.csv`, and the selection rationale. |
| `tests/` | Regression suite — every fixed bug, frozen. |

## The four decisions that define this system

### 1. Structure comes from the PDF, not from heuristics

Every indexed guideline carries a bookmark outline, so `pypdf` yields
`(title, level, page)` for each section and the title is then located **at the
start of a line on its own page**. Locating it anywhere on the page put the
chapter heading "Education" inside the phrase "structured education programmes"
further down, truncating the section and cutting a chunk mid-word. Citation
quality is therefore a parsing property here, not a prompting one.

### 2. Two scores, two jobs

The ranking score (fused, reranked, content-type weighted) decides ordering.
The **raw cross-encoder score** is kept separately and is what the safety gate
reads. Measured on this corpus:

| Gate signal | ROC-AUC | In-scope min | Out-of-scope max | Overlap |
|---|---|---|---|---|
| Cosine | 0.9935 | 0.726 | 0.744 | **yes** |
| Cross-encoder | **1.000** | −0.786 | −2.671 | no (gap 1.885) |

Cosine measures embedding proximity; the cross-encoder reads query and passage
together and judges relevance. Cosine remains the fallback when reranking is
disabled, and the threshold sits at the **midpoint of the measured gap** rather
than at its edge.

### 3. Coverage ≠ Mention

The relevance gate asks "is there similar text?" — the wrong question. NG17
contains *"assess for coeliac disease… see NICE's guideline on coeliac
disease"*. A query about coeliac **treatment** retrieves that passage with high
confidence, and answering from it would present a screening instruction as a
treatment recommendation.

`cdss/coverage.py` asks whether the corpus provides **the kind of guidance
requested, for the topic asked about**:

```
NOT_COVERED        topic absent from the retrieved evidence
MENTIONED          topic appears only in passing
REFERRED_OUT       corpus names the topic and directs the reader elsewhere
PARTIALLY_COVERED  topic addressed, but not with the guidance kind requested
COVERED            an actionable recommendation of the requested kind exists
```

Only `COVERED` and `PARTIALLY_COVERED` may be answered. Three mechanisms make
this precise rather than a keyword hack:

* **Intent classification** — the query is typed as treatment / diagnosis /
  monitoring / dosing / referral, and the evidence must supply *that* kind.
* **Sentence-level co-occurrence** — a directive must govern the topic in the
  same sentence. Matching anywhere in the chunk let "offer an annual test for
  coeliac disease" count as treatment guidance.
* **Object checking** — for treatment claims the sentence must also name
  something treatment-like (drug, therapy, dose). The verb alone is ambiguous:
  "offer" introduces both tests and medicines.

The result is that the same topic gets different verdicts by intent:

| Query | Verdict |
|---|---|
| "What is the treatment for coeliac disease?" | `REFERRED_OUT` → refuse |
| "How often should coeliac disease be screened for in children with diabetes?" | `COVERED` → answer |

Everything here is mechanical string analysis over retrieved text. No second
model is involved, so the check cannot invent a justification of its own.

### 4. Scope rules maintain themselves

Each declared exclusion in `cdss/corpus.py` names the document that covers it
and is **active only while that document is absent from the index**. Indexing
NG3 stops pregnancy questions being refused automatically, with no second place
to remember to edit. `tests/test_regression.py` asserts both directions for
every rule.

## How leakage is prevented structurally

Discipline is not a mechanism, so the dataset design makes leakage difficult:

* Known-item queries are grouped by **normalised query text** and assigned to a
  split by a hash of that text. The same heading occurs in several guidelines,
  so keying on the section emitted duplicate queries that landed in different
  splits.
* Near-identical headings are merged before assignment.
* Hand-written clinical queries carry an explicit `origin`. Queries used during
  development are pinned to calibration/validation; test queries were written
  afterwards.
* Negatives are separated by source: USPSTF topics (used in earlier calibration)
  stay out of test; NICE non-diabetes titles, never used before, form the test
  negatives.
* Gold labels are stored as `(doc_id, section title)`, not chunk ids, so one
  label set stays valid across every chunking variant — which is what makes the
  chunking experiments comparable at all.

`evaluation/leakage_audit.py` re-checks all of this and fails loudly.

## Experiment methodology

Two methodological bugs were found and fixed in the runner itself before any
result was trusted:

1. **Queries were rebuilt per variant**, so removing a document also removed the
   questions about it — which made a smaller corpus look artificially good. The
   runner now refuses to run without a fixed query set built from the full corpus.
2. **Gold labels were chunk ids**, which change whenever chunking changes. They
   are now resolved per variant from section identity.

Selection is safety-first and never trades the first criterion for the second:
scope safety → retrieval quality → latency → simplicity. See
[experiments/README.md](experiments/README.md).

## Known limitations

Stated rather than hidden:

- **Faithfulness is lexical**, so it rewards answers that reuse the guideline's
  wording, and is meaningless in offline extractive mode where the answer *is*
  the retrieved text.
- **Known-item queries restate their own source headings**, which flatters
  lexical retrieval. They are reported separately from paraphrased clinical
  questions for that reason.
- **Relevance labels are keyword- and section-based**, not clinician-adjudicated.
- **Endocrinology coverage is thyroid-only.** Adrenal, pituitary and parathyroid
  guidance is not indexed, so those questions are correctly unanswerable — but
  the domain is only partly covered.
- **The coverage classifier is rule-based.** It handles the referral and intent
  patterns present in NICE guidelines; a differently-worded corpus would need
  its patterns extended.
