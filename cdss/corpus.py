"""Day 1 — clinical scope: which guideline PDFs the system is allowed to answer from.

Every document here is a freely downloadable, official guideline PDF. The
`licence` and `usage` fields record the Day-1 legal check; `enabled` marks the
approved scope. Alternates stay in the registry (disabled) so scope changes are
a one-line edit rather than a rewrite.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    ref: str                 # publisher's own identifier, e.g. NG28
    publisher: str
    url: str                 # PDF
    landing_page: str        # human-readable page the PDF belongs to
    published: str
    last_updated: str
    scope: str               # what clinical questions it may be used for
    licence: str
    usage: str               # the Day-1 legal finding
    enabled: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


CORPUS: list[Document] = [
    Document(
        doc_id="nice-ng28",
        title="Type 2 diabetes in adults: management",
        ref="NG28",
        publisher="National Institute for Health and Care Excellence (NICE)",
        url="https://www.nice.org.uk/guidance/ng28/resources/"
            "type-2-diabetes-in-adults-management-pdf-1837338615493",
        landing_page="https://www.nice.org.uk/guidance/ng28",
        published="2015-12-02",
        last_updated="2026-02-18",
        scope="Adults (18+) with type 2 diabetes: education, diet, cardiovascular risk, "
              "HbA1c targets, drug treatment, insulin, complications.",
        licence="© NICE. Subject to the NICE Notice of Rights "
                "(https://www.nice.org.uk/terms-and-conditions#notice-of-rights).",
        usage="Free to download for research, study and in-house use. Used here as a "
              "locally indexed evidence source with citation back to NICE; the PDF is "
              "not redistributed and answers link to the source page.",
    ),
    Document(
        doc_id="nice-ng17",
        title="Type 1 diabetes in adults: diagnosis and management",
        ref="NG17",
        publisher="National Institute for Health and Care Excellence (NICE)",
        url="https://www.nice.org.uk/guidance/ng17/resources/"
            "type-1-diabetes-in-adults-diagnosis-and-management-pdf-1837276469701",
        landing_page="https://www.nice.org.uk/guidance/ng17",
        published="2015-08-26",
        last_updated="2022-08-17",
        scope="Adults (18+) with type 1 diabetes: diagnosis, education, blood glucose "
              "monitoring, insulin regimens, hypoglycaemia, DKA, complications.",
        licence="© NICE. Subject to the NICE Notice of Rights.",
        usage="Same basis as NG28.",
    ),

    Document(
        doc_id="nice-ng3",
        title="Diabetes in pregnancy: management from preconception to the postnatal period",
        ref="NG3",
        publisher="National Institute for Health and Care Excellence (NICE)",
        url="https://www.nice.org.uk/guidance/ng3/resources/"
            "diabetes-in-pregnancy-management-from-preconception-to-the-postnatal-period-pdf-51038446021",
        landing_page="https://www.nice.org.uk/guidance/ng3",
        published="2015-02-25",
        last_updated="2020-12-16",
        scope="Pre-existing type 1/type 2 diabetes and gestational diabetes: "
              "preconception care, monitoring, targets, treatment in pregnancy, "
              "intrapartum and postnatal care.",
        licence="© NICE. Subject to the NICE Notice of Rights.",
        usage="Same basis as NG28.",
    ),
    Document(
        doc_id="nice-ng18",
        title="Diabetes (type 1 and type 2) in children and young people: diagnosis and management",
        ref="NG18",
        publisher="National Institute for Health and Care Excellence (NICE)",
        url="https://www.nice.org.uk/guidance/ng18/resources/"
            "diabetes-type-1-and-type-2-in-children-and-young-people-diagnosis-and-management-pdf-1837278149317",
        landing_page="https://www.nice.org.uk/guidance/ng18",
        published="2015-08-01",
        last_updated="2023-05-11",
        scope="Children and young people under 18 with type 1 or type 2 diabetes: "
              "diagnosis, insulin, monitoring, DKA, complications, transition to "
              "adult services.",
        licence="© NICE. Subject to the NICE Notice of Rights.",
        usage="Same basis as NG28.",
    ),
    Document(
        doc_id="nice-ng19",
        title="Diabetic foot problems: prevention and management",
        ref="NG19",
        publisher="National Institute for Health and Care Excellence (NICE)",
        url="https://www.nice.org.uk/guidance/ng19/resources/"
            "diabetic-foot-problems-prevention-and-management-pdf-1837279828933",
        landing_page="https://www.nice.org.uk/guidance/ng19",
        published="2015-08-26",
        last_updated="2019-10-11",
        scope="Diabetic foot risk assessment, ulceration, infection and Charcot "
              "arthropathy, across all care settings.",
        licence="© NICE. Subject to the NICE Notice of Rights.",
        usage="Same basis as NG28.",
    ),
    Document(
        doc_id="nice-ng242",
        title="Diabetic retinopathy: management and monitoring",
        ref="NG242",
        publisher="National Institute for Health and Care Excellence (NICE)",
        url="https://www.nice.org.uk/guidance/ng242/resources/"
            "diabetic-retinopathy-management-and-monitoring-pdf-66143953240261",
        landing_page="https://www.nice.org.uk/guidance/ng242",
        published="2024-08-13",
        last_updated="2024-08-13",
        scope="Monitoring and treatment of diabetic retinopathy and diabetic "
              "macular oedema in people with diabetes.",
        licence="© NICE. Subject to the NICE Notice of Rights.",
        usage="Same basis as NG28.",
    ),

    # ---- endocrinology beyond diabetes ------------------------------------
    # The domain is Diabetes & Endocrinology. The six guidelines above are all
    # diabetes; a content audit found adrenal, pituitary and parathyroid terms
    # entirely absent and thyroid mentioned 5 times in total. NG145 is the
    # thyroid guideline that closes the largest part of that gap. Its effect on
    # in-domain precision is measured, not assumed — see experiments/README.md.
    Document(
        doc_id="nice-ng145",
        title="Thyroid disease: assessment and management",
        ref="NG145",
        publisher="National Institute for Health and Care Excellence (NICE)",
        url="https://www.nice.org.uk/guidance/ng145/resources/"
            "thyroid-disease-assessment-and-management-pdf-66141781496773",
        landing_page="https://www.nice.org.uk/guidance/ng145",
        published="2019-11-20",
        last_updated="2023-10-12",
        scope="Thyroid disease in adults, children and young people: investigation "
              "of suspected disease, hypothyroidism, hyperthyroidism, thyroid "
              "enlargement and nodules, and monitoring.",
        licence="© NICE. Subject to the NICE Notice of Rights.",
        usage="Same basis as NG28.",
    ),

    # ---- pre-checked alternates (enable by flipping `enabled`) -------------
    Document(
        doc_id="who-glp1",
        title="WHO guideline on the use of glucagon-like peptide-1 (GLP-1) therapies",
        ref="WHO-GLP1-2025",
        publisher="World Health Organization",
        url="https://s3.amazonaws.com/files.magicapp.org/guideline/"
            "6536c5ab-d6c8-4908-8a4c-0189ef096766/published_guideline_10807-1_1.pdf",
        landing_page="https://app.magicapp.org/#/guideline/LrRxrL",
        published="2025-12-01",
        last_updated="2025-12-01",
        scope="GLP-1 receptor agonists in adults with obesity, including those with "
              "type 2 diabetes.",
        licence="CC BY-NC-SA 3.0 IGO (WHO standard licence).",
        usage="Most permissive licence of the candidates — explicit reuse rights with "
              "attribution. Enable when broader pharmacotherapy scope is wanted.",
        enabled=False,
    ),
]

BY_ID = {d.doc_id: d for d in CORPUS}

# --------------------------------------------------------------------------
# Declared exclusions.
#
# Embedding similarity cannot separate an adjacent-domain question from an
# in-scope one: "insulin dose for a 6-year-old" is lexically and semantically
# diabetes, and scores as highly against the adult guidelines as a genuine
# in-scope question. If the guideline that actually answers it is not indexed,
# the system must refuse rather than generalise across populations.
#
# Each rule names the document that covers the topic. The rule is **active only
# while that document is disabled** — index NG3 and pregnancy questions stop
# being refused automatically, with no second place to remember to edit.
# --------------------------------------------------------------------------
TOPIC_RULES: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"\b(pregnan\w*|gestational|preconception|postnatal|breastfeed\w*)\b", re.I),
     "nice-ng3", "diabetes in pregnancy"),
    (re.compile(r"\b(child\w*|paediatric|pediatric|infant|toddler|adolescent|teenager|"
                r"young people|neonat\w*|\d{1,2}[-\s]year[-\s]old)\b", re.I),
     "nice-ng18", "diabetes in children and young people"),
    (re.compile(r"\b(foot ulcer|diabetic foot|charcot|foot infection)\b", re.I),
     "nice-ng19", "diabetic foot problems"),
    (re.compile(r"\b(retinopathy|macular o?edema|maculopathy)\b", re.I),
     "nice-ng242", "diabetic retinopathy"),
]


def scope_violation(query: str, enabled_ids: set[str] | None = None) -> str | None:
    """Reason a query falls outside the *indexed* corpus, or None if covered.

    `enabled_ids` defaults to the corpus registry; pass the doc_ids actually in
    the index when a build used a subset.
    """
    if enabled_ids is None:
        enabled_ids = {d.doc_id for d in CORPUS if d.enabled}
    for pattern, doc_id, topic in TOPIC_RULES:
        if doc_id in enabled_ids:
            continue  # the covering guideline is indexed — the topic is in scope
        if pattern.search(query or ""):
            covering = BY_ID.get(doc_id)
            ref = covering.ref if covering else doc_id
            return f"{topic} — covered by NICE {ref}, which is not indexed"
    return None


def active(doc_ids: list[str] | None = None) -> list[Document]:
    if doc_ids:
        missing = [d for d in doc_ids if d not in BY_ID]
        if missing:
            raise SystemExit(f"unknown doc_id(s): {missing}. Known: {list(BY_ID)}")
        return [BY_ID[d] for d in doc_ids]
    return [d for d in CORPUS if d.enabled]
