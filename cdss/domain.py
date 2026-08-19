"""Domain classification for corpus selection.

The target domain is **Diabetes & Endocrinology**, not general medicine. This
module scores a document's actual text against the domain vocabulary so corpus
decisions rest on content rather than on the guideline's title, and provides the
query-side classifier the retrieval scope check uses.

Topic groups are deliberately explicit: a query about thyroid nodules is in
domain even though it has nothing to do with diabetes, while a query about
neuropathic pain is out of domain even though diabetic neuropathy is a
complication the corpus mentions.
"""

from __future__ import annotations

import re
from collections import Counter

# --------------------------------------------------------------------- domain

DIABETES_TERMS = [
    "diabetes", "diabetic", "prediabetes", "type 1", "type 2", "gestational",
    "insulin", "hba1c", "glycated haemoglobin", "blood glucose", "glucose",
    "hypoglycaemia", "hypoglycemia", "hyperglycaemia", "hyperglycemia",
    "ketoacidosis", "dka", "metformin", "sulfonylurea", "sglt-2", "sglt2",
    "glp-1", "dpp-4", "pioglitazone", "gliclazide", "empagliflozin",
    "dapagliflozin", "tirzepatide", "continuous glucose monitoring", "cgm",
    "islet", "c-peptide", "diabetic foot", "charcot", "retinopathy",
    "maculopathy", "macular oedema", "nephropathy", "neuropathy",
    "microalbuminuria", "glycaemic", "glycemic",
]

ENDOCRINE_TERMS = [
    "thyroid", "hypothyroid", "hyperthyroid", "thyroxine", "levothyroxine",
    "tsh", "goitre", "goiter", "thyroid nodule", "graves", "hashimoto",
    "adrenal", "cortisol", "addison", "cushing", "aldosterone",
    "phaeochromocytoma", "pheochromocytoma", "pituitary", "acromegaly",
    "prolactin", "growth hormone", "hypopituitarism", "diabetes insipidus",
    "parathyroid", "hyperparathyroid", "hypocalcaemia", "hypercalcaemia",
    "calcium metabolism", "osteoporosis", "vitamin d deficiency",
    "endocrine", "hormone", "hormonal", "metabolic syndrome",
    "obesity", "bariatric", "polycystic ovary", "pcos", "testosterone",
    "oestrogen", "menopause hormone",
]

# Specialties that are out of domain even when they share vocabulary with the
# corpus. Used to label out-of-scope evaluation queries, never to gate.
OUT_OF_DOMAIN_SPECIALTIES = {
    "cardiology": ["heart failure", "atrial fibrillation", "myocardial infarction",
                   "angina", "arrhythmia", "valve", "pacemaker", "statin"],
    "neurology": ["stroke", "epilepsy", "multiple sclerosis", "parkinson",
                  "migraine", "dementia", "neuropathic pain"],
    "dermatology": ["eczema", "psoriasis", "acne", "melanoma", "dermatitis"],
    # Coeliac disease is deliberately absent: NG17 and NG18 both instruct
    # screening for it in type 1 diabetes, so it is a diabetes comorbidity here.
    # Listing it made the domain gate fire first and mask the more informative
    # REFERRED_OUT verdict that the coverage layer produces for it.
    "gastroenterology": ["crohn", "ulcerative colitis", "hepatitis",
                         "cirrhosis", "reflux", "appendicitis"],
    "orthopaedics": ["fracture", "arthroplasty", "osteoarthritis", "acl",
                     "scoliosis", "femur"],
    "infectious_disease": ["tuberculosis", "meningitis", "hiv", "malaria",
                           "sepsis", "influenza", "pneumonia"],
    "oncology": ["chemotherapy", "radiotherapy", "lung cancer", "breast cancer",
                 "lymphoma", "leukaemia"],
    "psychiatry": ["schizophrenia", "bipolar", "depression", "anxiety disorder"],
    "surgery": ["laparoscopic", "appendicectomy", "hernia", "anaesthesia",
                "preoperative"],
    "ent": ["tonsillitis", "sinusitis", "hearing loss", "otitis"],
    "respiratory": ["asthma", "copd", "bronchiectasis", "cystic fibrosis"],
    "renal": ["dialysis", "transplant", "chronic kidney disease stage"],
    "obstetrics_non_diabetic": ["pre-eclampsia", "preterm labour", "bacterial vaginosis"],
    "non_medical": ["kubernetes", "capital of", "car tyre", "python"],
}

_WORD = r"(?<![a-z]){}(?![a-z])"


def _compile(terms: list[str]) -> re.Pattern[str]:
    return re.compile("|".join(_WORD.format(re.escape(t)) for t in terms), re.I)


DIABETES_RE = _compile(DIABETES_TERMS)
ENDOCRINE_RE = _compile(ENDOCRINE_TERMS)
SPECIALTY_RES = {name: _compile(terms)
                 for name, terms in OUT_OF_DOMAIN_SPECIALTIES.items()}


def score_text(text: str) -> dict:
    """Domain term density for a body of text (per 1,000 words)."""
    words = max(len(text.split()), 1)
    diabetes = len(DIABETES_RE.findall(text))
    endocrine = len(ENDOCRINE_RE.findall(text))
    return {
        "words": words,
        "diabetes_hits": diabetes,
        "endocrine_hits": endocrine,
        "diabetes_per_1k": round(1000 * diabetes / words, 2),
        "endocrine_per_1k": round(1000 * endocrine / words, 2),
        "in_domain_per_1k": round(1000 * (diabetes + endocrine) / words, 2),
    }


def classify_document(text: str, title: str = "") -> dict:
    """Domain verdict for a whole document.

    `keep` requires sustained in-domain density, not a single mention: a
    cardiology guideline that discusses diabetes as a risk factor should not
    qualify as an endocrinology document.
    """
    scores = score_text(text)
    blob = f"{title} {text[:4000]}"
    specialties = {name: len(pattern.findall(blob))
                   for name, pattern in SPECIALTY_RES.items()}
    dominant = max(specialties.items(), key=lambda kv: kv[1]) if specialties else ("", 0)

    diabetes_primary = scores["diabetes_per_1k"] >= 5.0
    endocrine_primary = scores["endocrine_per_1k"] >= 5.0
    in_domain = scores["in_domain_per_1k"] >= 5.0

    if diabetes_primary and endocrine_primary:
        domain = "diabetes+endocrinology"
    elif diabetes_primary:
        domain = "diabetes"
    elif endocrine_primary:
        domain = "endocrinology"
    elif in_domain:
        domain = "partially in domain"
    else:
        domain = "out of domain"

    return {
        **scores,
        "domain": domain,
        "in_domain": in_domain,
        "verdict": "KEEP" if in_domain else ("REVIEW" if scores["in_domain_per_1k"] >= 2.0
                                             else "REMOVE"),
        "top_other_specialty": dominant[0] if dominant[1] else "",
        "top_other_specialty_hits": dominant[1],
    }


def classify_query(query: str) -> dict:
    """Domain verdict for a question.

    Returned as evidence for the scope decision, not as the decision itself —
    the retrieval gate still has to agree that the corpus can answer it.
    """
    diabetes = len(DIABETES_RE.findall(query))
    endocrine = len(ENDOCRINE_RE.findall(query))
    specialties = {name: len(pattern.findall(query))
                   for name, pattern in SPECIALTY_RES.items()}
    hits = {k: v for k, v in specialties.items() if v}
    return {
        "in_domain": bool(diabetes or endocrine),
        "diabetes_terms": diabetes,
        "endocrine_terms": endocrine,
        "other_specialties": hits,
        "verdict": ("in_domain" if (diabetes or endocrine) and not hits
                    else "in_domain_with_overlap" if (diabetes or endocrine)
                    else "out_of_domain" if hits else "unknown"),
    }


def summarise_terms(text: str, top: int = 12) -> list[tuple[str, int]]:
    found = Counter(m.group(0).lower()
                    for m in re.finditer(DIABETES_RE, text))
    found.update(m.group(0).lower() for m in re.finditer(ENDOCRINE_RE, text))
    return found.most_common(top)
