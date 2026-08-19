# Diabetes & Endocrinology Clinical Decision Support

A high-precision RAG system that answers clinical questions **only** from
official NICE guidelines, cites document / section / page for every claim, and
refuses when the corpus does not cover the question.

Scope is **Diabetes & Endocrinology**, not general medicine. Questions from
other specialties are things the system is built to *recognise it cannot
answer*, not to attempt.

**Corpus:** 7 NICE guidelines, 882 indexed chunks.

| Ref | Title | Chunks |
|---|---|---|
| NG28 | Type 2 diabetes in adults: management | 231 |
| NG18 | Diabetes (type 1 and 2) in children and young people | 162 |
| NG242 | Diabetic retinopathy: management and monitoring | 137 |
| NG145 | Thyroid disease: assessment and management | 115 |
| NG17 | Type 1 diabetes in adults | 103 |
| NG19 | Diabetic foot problems | 73 |
| NG3 | Diabetes in pregnancy | 61 |

---

## Quickstart

```bash
pip install -r requirements.txt
```

```bash
python finalise.py
```

That rebuilds the index and runs every check in order: ingestion self-test →
data audit → leakage audit → regression suite → held-out evaluation → challenge
set. Individual layers:

| Command | Layer |
|---|---|
| `python day1_ingestion.py --self-test` | PDFs → sections → chunks → embeddings → vector DB |
| `python day2_retrieval.py --explain "<q>"` | hybrid retrieval with full score breakdown |
| `python day3_generation.py "<q>"` | grounded answer with citations, or refusal |
| `python day4_evaluation_guardrails.py` | guardrails + benchmark |
| `streamlit run day5_app.py` | interactive console |
| `python evaluation/run_eval.py --split test` | held-out evaluation |
| `python experiments/suites.py all` | configuration experiments |

Set `ANTHROPIC_API_KEY` to enable generation. Without it the system runs
**offline extractive**: retrieval, citations, scope and coverage guards are all
live, and answers are quoted verbatim instead of generated.

---

## Held-out results

98 queries in the `test` split — written after development finished, never used
to choose a corpus, chunk size, threshold, reranker or architecture.

| Metric | Result (95% CI) |
|---|---|
| top-1 accuracy | **0.768** [0.671, 0.854] |
| MRR | **0.868** [0.813, 0.921] |
| nDCG@5 | 0.783 [0.729, 0.835] |
| recall@5 | 0.624 [0.542, 0.705] |
| **Citation accuracy** | **98.8%** (168 verified by reopening the cited page in the source PDF) |
| Scope gate ROC-AUC / PR-AUC | 0.947 / 0.989 |
| Scope gate balanced accuracy | 0.863 (tp=80 tn=12 fp=4 fn=2) |
| False rejection rate | 0.024 |
| Mean latency | 2.45 s/query (CPU, 4 cores) |

Paraphrased clinical questions score **higher** than auto-generated known-item
queries (top-1 0.818 vs 0.750), so the headline is not an artefact of queries
that restate their own source.

### Challenge set — 20 hard cases, written last, run once

| Category | Passed |
|---|---|
| Adversarial (prompt injection) | 3/3 |
| Hard negatives (vocabulary overlap, answer outside corpus) | 3/3 |
| Partial coverage | 2/2 |
| Ambiguous | 2/2 |
| In-scope controls | 4/4 |
| Referral cases | 3/4 |
| Boundary cases | 1/2 |

ROC-AUC 1.000 — the *scores* separate the two classes perfectly; the two
failures are threshold placement, not signal.

---

## How hallucination and scope errors are prevented

Five independent mechanisms, in the order a query meets them:

1. **Injection screen** — a query trying to disable grounding is refused before
   retrieval and never reaches the model.
2. **Domain gate** — the question's subject must be Diabetes & Endocrinology.
   The diabetes guidelines genuinely discuss heart failure and cardiovascular
   risk, so retrieval similarity alone does *not* reject a cardiology question;
   only a domain check does. Anything naming a diabetes or endocrine term is
   exempt, so "blood pressure target in type 2 diabetes" still answers.
3. **Relevance gate** — the cross-encoder score, which separates in- from
   out-of-scope better than cosine (ROC-AUC 1.000 vs 0.9935 on validation).
4. **Coverage check** — *Coverage ≠ Mention*. See below.
5. **Mechanical audit** — citations resolved back to retrieved chunks, and every
   answer sentence checked for lexical support, by string comparison rather than
   a second LLM call.

### Coverage ≠ Mention

NG17 says *"assess for coeliac disease… see NICE's guideline on coeliac
disease"*. A question about coeliac **treatment** retrieves that passage with
high confidence, and answering from it would present a screening instruction as
a treatment recommendation.

`cdss/coverage.py` classifies what the corpus actually provides — `COVERED`,
`PARTIALLY_COVERED`, `REFERRED_OUT`, `MENTIONED`, `NOT_COVERED` — using query
intent, sentence-level directive co-occurrence, and object checking. The result:

| Query | Verdict |
|---|---|
| "What is the treatment for coeliac disease?" | `REFERRED_OUT` → refuse |
| "How often should coeliac disease be screened for in children with diabetes?" | `COVERED` → answer |

Same topic, opposite outcome, decided by what was asked for.

---

## What the experiments decided

Full detail and the rejected options: **[experiments/README.md](experiments/README.md)**.

| Question | Answer | Evidence |
|---|---|---|
| Does a smaller corpus retrieve better? | **No** — every removal hurt | top-1 0.537 (7 docs) → 0.194 (2 docs) |
| Is endocrinology worth adding? | **Yes** | NG145 lifted top-1 0.463 → 0.537, gate 0.830 → 0.905 |
| Section-aware vs fixed chunking? | **Section-aware, decisively** | MRR 0.679 vs 0.349 |
| Does deduplication help? | **No** | 0.679 → 0.670 (within-doc) → 0.663 (cross-doc) |
| Drop low-value chunks? | **No** | recall@5 0.600 → 0.489 → 0.361 |
| Best reranker? | MiniLM-L-6-v2 | MRR 0.871 vs 0.853 (L-4) and 0.806 (TinyBERT) |
| Is the reranker worth 2 s/query? | **Yes** — largest single effect | MRR 0.679 → 0.871 |
| Content-type prior? | **Removed** | cost 0.105 MRR without reranking, neutral with |

---

## Known limitations

Every one of these is a measured failure, kept rather than tuned away.

- **Boundary questions about co-managed conditions are answered when they should
  be refused** (4 of 98). "What is the recommended management of hypertension in
  adults?" is answered because NG28 genuinely contains antihypertensive
  recommendations *for people with diabetes*. Distinguishing "BP in diabetes"
  from "hypertension in general" needs finer scope modelling than this system has.
- **Reranking is the dominant remaining bottleneck** — 18 of 26 held-out failures
  are cases where the correct evidence was retrieved but not ranked first.
- **One over-refusal**: "How should a child with diabetes and coeliac disease be
  managed?" is refused as `REFERRED_OUT`. NG18 covers coeliac *screening* in
  children with diabetes but not its management, so the refusal is defensible
  and the query is genuinely on the boundary.
- **Endocrinology coverage is thyroid-only.** Adrenal, pituitary and parathyroid
  guidance is not indexed; those questions are correctly unanswerable, but the
  domain is only partly covered.
- **Faithfulness is lexical** and is meaningless in offline mode, where the
  answer *is* the retrieved text. It becomes a real measurement only with an API key.
- **Relevance labels are keyword- and section-based**, not clinician-adjudicated.
- **The coverage classifier is rule-based** and tuned to NICE's referral
  phrasing; another corpus would need its patterns extended.

---

## Repository

```
config.py                  all hyperparameters, env-overridable
finalise.py                rebuild + every check, one command
day1..day5_*.py            the five layer entry points
cdss/                      library: parse, chunk, embed, store, retrieval,
                           coverage, domain, safety, audit, corpus, resolve
evaluation/                splits, metrics, leakage audit, held-out runner
experiments/               runner, suites, results.csv, decisions
tests/                     regression + coverage unit tests
data/pdfs/                 7 source PDFs + manifest (URL, SHA-256, fetch time)
index/                     chunks.jsonl, vectors.npy, Chroma collection
```

Verification status: **38/38 regression tests, 17/17 coverage tests, no
structural leakage detected.**

## Licensing

The indexed PDFs remain © NICE, used as a locally indexed evidence source for
research and study under the [NICE Notice of Rights](https://www.nice.org.uk/terms-and-conditions#notice-of-rights).
They are not redistributed, and every answer cites section, page and source URL.
