---
title: Diabetes & Endocrinology CDSS
emoji: 🩺
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
license: mit
short_description: Grounded clinical answers from NICE diabetes & thyroid guidelines
---

# Diabetes & Endocrinology Clinical Decision Support

A retrieval-augmented system that answers clinical questions **only** from seven
official NICE guidelines, cites document / section / page for every claim, and
refuses when the corpus does not cover the question.

## What makes it different

Most RAG demos answer whenever retrieval finds similar text. This one asks a
second question first: *does the corpus provide the kind of guidance being
requested?*

NG17 contains "assess for coeliac disease… see NICE's guideline on coeliac
disease". A question about coeliac **treatment** retrieves that passage with high
confidence — and answering from it would present a screening instruction as a
treatment recommendation. The coverage layer classifies it `REFERRED_OUT` and
refuses, while "how often should coeliac disease be screened for in children with
diabetes?" is answered from the same passage.

## Held-out results

98 queries written after development finished, never used to tune anything:

| Metric | Result |
|---|---|
| top-1 accuracy | 0.768 [0.671, 0.854] |
| MRR | 0.868 [0.813, 0.921] |
| Citation accuracy | 98.8% — verified by reopening the cited page in the source PDF |
| Scope gate ROC-AUC | 0.947 |
| False rejection rate | 0.024 |

Known limitations, including the four boundary questions it answers when it
should refuse, are documented in the project repository.

## API

```python
from gradio_client import Client

client = Client("Ibrahim0223/diabetes-endocrinology-cdss")
result = client.predict("How often should HbA1c be measured?", 5, api_name="/answer")
print(result[2])
```

- `/answer` — grounded answer, citations, safety audit
- `/search` — retrieved evidence with scores, no answer
- `/health` — index size and configuration

## Corpus

NICE **NG28**, **NG17**, **NG3**, **NG18**, **NG19**, **NG242**, **NG145**.

The PDFs are **not stored in this Space**. They are downloaded from nice.org.uk
on first boot and indexed locally, so nothing is redistributed here. Guideline
text is © NICE, subject to the
[NICE Notice of Rights](https://www.nice.org.uk/terms-and-conditions#notice-of-rights);
excerpts are returned with citations and links to the source.

## Generation

Without an `ANTHROPIC_API_KEY` secret the Space runs in **extractive** mode:
retrieval, citations, the domain gate and the coverage guard are all live, and
answers are quoted verbatim from the guideline rather than generated. Add the
secret in Space settings to enable the generation layer.

## Not medical advice

A retrieval tool over public guidelines, for research and education. Always
consult the full guideline and a qualified clinician.
