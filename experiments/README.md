# Experiments

Every configuration decision in this project is a measurement, logged in
[`results.csv`](results.csv). This file records what was tried, what won, and —
where it matters more — what was tried and **rejected**.

```bash
python experiments/suites.py all --split validation
python experiments/summarise.py
```

## Rules the experiments follow

1. **Selection happens on validation only.** The held-out `test` split and the
   `challenge` set are never used to choose a corpus, a chunk size, a reranker,
   a threshold, or an architecture.
2. **The query set is fixed across variants.** Built once from the full corpus
   and reused, so removing a document does not also remove the questions about it.
3. **Gold labels are section identities, not chunk ids**, so one label set stays
   valid when chunking changes.
4. **Sweeps run without the reranker.** On a 4-core CPU the cross-encoder costs
   ~0.5 s per query; sweep numbers are comparable to each other, not to production.
5. **Ranking is safety-first**: scope safety → retrieval quality → latency →
   simplicity. A configuration that gains retrieval while losing scope safety is
   not an improvement.

## Two methodology bugs found in the runner itself

Both were found by results that looked too good, and both were fixed before any
number here was trusted:

| Bug | Effect | Fix |
|---|---|---|
| Queries rebuilt per variant | A 2-document corpus scored *better* than 7, because dropping documents dropped their questions | Runner now refuses to run without a fixed query set |
| Gold labels stored as chunk ids | Chunking experiments compared against labels that no longer resolved | Labels resolved per variant from `(doc_id, section title)` |

Before the fix, `corpus-core-2` measured top-1 0.382. After it, the same
configuration measures **0.194**. The first number was an artefact.

## Corpus selection — does every document earn its place?

The domain is Diabetes & Endocrinology, so the question was both "is anything
here noise?" and "is anything missing?". A content audit (`python -m cdss.audit`,
`cdss/domain.py`) found all six original guidelines strongly in-domain
(27–81 diabetes terms per 1,000 words) but **endocrinology beyond diabetes
essentially absent**: adrenal, pituitary and parathyroid terms appeared zero
times, thyroid five times in total. NICE **NG145 (Thyroid disease)** was added to
close the largest part of that gap.

| Experiment | Chunks | top-1 | MRR | recall@5 | Gate BA |
|---|---|---|---|---|---|
| **corpus-all-7** (6 diabetes + NG145) | 882 | **0.537** | **0.679** | **0.685** | **0.905** |
| corpus-no-ng19 (drop foot) | 809 | 0.507 | 0.639 | 0.646 | 0.890 |
| corpus-no-ng18 (drop paediatrics) | 720 | 0.492 | 0.609 | 0.606 | 0.875 |
| corpus-diabetes-6 (no endocrinology) | 767 | 0.463 | 0.570 | 0.574 | 0.830 |
| corpus-no-ng242 (drop retinopathy) | 745 | 0.448 | 0.557 | 0.550 | 0.845 |
| corpus-core-2 (NG28 + NG17 only) | 334 | 0.194 | 0.258 | 0.277 | 0.666 |

**Conclusion: reducing the corpus does not help here.** Every removal costs
retrieval quality *and* scope-gate accuracy — the latter because a question the
corpus cannot answer produces weaker, noisier evidence that is harder to
separate from a genuine out-of-domain query.

Adding NG145 was worth it on its own terms: **top-1 0.463 → 0.537 (+0.074)** and
gate balanced accuracy **0.830 → 0.905**. It added domain coverage without
adding noise, which is the test a new document has to pass.

This is the opposite of the "less data is better" hypothesis, and it is the
reason the hypothesis was tested rather than assumed.

## Deduplication — what the audit found, and what it was worth

`python -m cdss.audit` found 96 near-duplicate pairs at cosine ≥ 0.95 (80 within
a document, 16 across documents). The distinction matters:

* **Within-document** repeats are genuine redundancy — NICE restates standing
  disclaimers at the head of each relevant section, and each copy is indexed
  separately, so one query can fill several top-k slots with the same sentence.
* **Cross-document** near-duplicates are *not* redundant. NG28 §1.2.2 and NG17
  §1.3.4 state the same structured-education recommendation for different
  populations. Dropping either makes one population unanswerable.

The `clean-dedupe-all` variant exists to demonstrate that removing the second
kind is harmful, not to be adopted.

## Chunking — strategy first, then size

| Experiment | Chunks | top-1 | MRR | recall@5 | Gate BA |
|---|---|---|---|---|---|
| **section-aware, 1100/150** | 882 | 0.537 | 0.679 | **0.685** | 0.905 |
| fixed-size, 1100/150 | 767 | 0.254 | 0.349 | 0.354 | 0.888 |
| section, 700 chars | 1317 | **0.567** | **0.713** | 0.645 | 0.918 |
| section, 1536 chars | 631 | 0.507 | 0.626 | 0.667 | 0.925 |
| section, 2048 chars | 505 | 0.433 | 0.565 | 0.585 | 0.903 |
| section, 3072 chars | 362 | 0.433 | 0.543 | 0.573 | 0.882 |
| overlap 0 | 857 | 0.537 | 0.681 | 0.687 | 0.890 |
| overlap 300 | 895 | 0.537 | 0.685 | 0.685 | 0.905 |

**Section-aware chunking nearly doubles retrieval over fixed-size windows**
(MRR 0.679 vs 0.349) — the largest structural effect in the project, and the
justification for outline-driven parsing.

700-character chunks win top-1 and MRR but *lose* recall@5. The generator is
given the top-k, so being in the context at all matters more than exact rank,
and 1100 was kept. Two corrections were made to the selection rule to reach that
conclusion honestly, both **before** looking at which config they favoured:

* Gate differences below ~0.04 are within one-query noise on 14 negatives, so
  they are banded rather than compared at the third decimal.
* `recall@5` was moved ahead of MRR for the reason above.

Overlap barely matters between 150 and 300; overlap 0 costs gate accuracy.

## Cleaning — does removing data help?

| Experiment | Chunks | top-1 | MRR | recall@5 | Gate BA |
|---|---|---|---|---|---|
| **no cleaning** | 882 | 0.537 | **0.679** | **0.600** | 0.905 |
| dedupe within document | 852 | 0.522 | 0.670 | 0.596 | 0.905 |
| dedupe across documents | 849 | 0.507 | 0.663 | 0.596 | 0.905 |
| drop research + glossary | 809 | 0.552 | 0.646 | 0.489 | 0.890 |
| also drop committee rationale | 535 | 0.448 | 0.498 | 0.361 | 0.910 |

**No.** Every removal is neutral-to-harmful, and dropping content types costs
recall@5 heavily (0.600 → 0.361). No chunks are removed in production.

## Retrieval architecture

| Experiment | MRR | Gate BA |
|---|---|---|
| dense only | 0.615 | 0.905 |
| BM25 only | 0.611 | 0.882 |
| dense + BM25 (RRF k=60) | 0.679 | 0.905 |
| dense + BM25, no content prior | **0.784** | 0.905 |
| RRF k=10 | **0.784** | 0.905 |
| RRF k=120 | 0.587 | 0.905 |
| candidate depth 10 / 20 / 30 / 50 | 0.701 / 0.679 / 0.676 / 0.672 | — |

Hybrid beats either arm alone. Two settings each gained ~0.105 MRR on their own —
and both gains **disappeared once the reranker was enabled**:

| Experiment | MRR | recall@5 | top-1 | Gate BA |
|---|---|---|---|---|
| baseline + reranker | 0.871 | 0.635 | 0.821 | 0.910 |
| RRF-10 + no-prior + reranker | 0.869 | 0.635 | 0.821 | 0.910 |

The cross-encoder re-reads all 20 candidates, so their prior ordering is
irrelevant. Both settings were still adopted — not for a production gain, which
is zero, but because they are large wins in the no-reranker fallback path and
dropping the prior removes a knob.

## Reranker

| Model | MRR | recall@5 | top-1 | Gate BA | ms/query |
|---|---|---|---|---|---|
| **ms-marco-MiniLM-L-6-v2** | **0.871** | **0.635** | **0.821** | **0.910** | 2399 |
| ms-marco-MiniLM-L-4-v2 | 0.853 | 0.621 | 0.791 | 0.895 | — * |
| ms-marco-TinyBERT-L-2-v2 | 0.806 | 0.604 | 0.716 | 0.866 | 1877 |

\* L-4's timing included its first-time model download and is not reported.

**Reranking is the single largest effect in the system**: MRR 0.679 → 0.871.
TinyBERT is 22% faster but costs 0.065 MRR *and* 0.044 gate accuracy; under
safety-first ordering that trade is refused.

## Final configuration

```
corpus      7 NICE guidelines (6 diabetes + NG145 thyroid), 882 chunks
chunking    section-aware, 1100 chars, 150 overlap, no dedupe, no drops
retrieval   dense (Chroma) + BM25, RRF k=10, depth 20/20, no content prior
reranker    cross-encoder/ms-marco-MiniLM-L-6-v2 over 20 candidates
gate        cross-encoder score >= -1.7, then domain check, then coverage check
```

## Results index

`results.csv` columns record every knob: dataset version, chunking strategy and
size, overlap, dedupe mode, dropped content types, chunk count, embedding model,
retrieval strategy, candidate depths, RRF constant, top-k, reranker and its
threshold, gate signal, split, and the full metric set with latency.

Suites:

| Suite | Question |
|---|---|
| `corpus` | Which documents belong in the index? |
| `chunking` | Section-aware vs fixed; size and overlap sweep |
| `cleaning` | Does deduplication or dropping low-value content help? |
| `retrieval` | Architecture, fusion, candidate depth, RRF damping |
| `reranker` | Which cross-encoder, and what does it cost? |
