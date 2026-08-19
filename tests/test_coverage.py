"""Regression tests for coverage classification.

Every case here comes from a real failure or a real near-miss. The negative
cases matter as much as the positive ones: a coverage check that refuses
everything would pass the coeliac test and be useless.

    python tests/test_coverage.py
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cdss.coverage import (Intent, classify_coverage, extract_referrals,
                           query_intent, topic_terms)


@dataclass
class FakeChunk:
    chunk_id: str
    text: str
    content_type: str = "recommendation"


# Real sentences from the indexed guidelines.
COELIAC = FakeChunk("ng17#a", (
    "1.11 Associated illness 1.11.1 In adults with type 1 diabetes who have "
    "unexplained weight loss, assess for coeliac disease. For guidance on testing "
    "for coeliac disease, see NICE's guideline on coeliac disease."))
HBA1C = FakeChunk("ng28#a", (
    "1.5 HbA1c measurement and targets Measurement 1.5.1 Measure HbA1c levels in "
    "adults with type 2 diabetes every 3 to 6 months until stable, then every 6 "
    "months once the HbA1c level and therapy are stable."))
METFORMIN = FakeChunk("ng28#b", (
    "1.20.2 When an adult with type 2 diabetes starts initial therapy with "
    "metformin and one or more other medicines: introduce the medicines one at a "
    "time, starting with metformin and checking tolerability."))
HYPERTENSION = FakeChunk("ng28#c", (
    "For adults with type 2 diabetes and hypertension, follow the recommendations "
    "in the NICE guideline on hypertension in adults."))
BP_RECOMMENDATION = FakeChunk("ng28#d", (
    "1.44.1 Offer antihypertensive medicine to adults with type 2 diabetes whose "
    "blood pressure is consistently above 140/90 mmHg, and measure blood pressure "
    "at least annually. See also the NICE guideline on hypertension in adults."))
FOOT = FakeChunk("ng19#a", (
    "1.3.1 Offer antibiotic treatment for a suspected diabetic foot infection, "
    "guided by local protocols. Refer to the multidisciplinary foot care service."))

PASSED, FAILED = [], []


def check(name: str, condition: bool, detail: str = "") -> None:
    (PASSED if condition else FAILED).append(name)
    print(f"  {'PASS' if condition else 'FAIL'}  {name}" + (f" — {detail}" if detail else ""))


def main() -> int:
    print("Intent detection")
    check("treatment intent", query_intent("What is the treatment for coeliac disease?")
          is Intent.TREATMENT)
    check("monitoring intent", query_intent("How often should HbA1c be measured?")
          is Intent.MONITORING)
    check("dosing intent", query_intent("What is the starting dose of metformin in mg?")
          is Intent.DOSING)
    check("diagnosis intent", query_intent("Which tests confirm hypothyroidism?")
          is Intent.DIAGNOSIS)

    print("\nTopic extraction strips the ask, keeps the subject")
    terms = topic_terms("What is the treatment for coeliac disease?")
    check("topic excludes intent words", "treatment" not in terms and "coeliac" in terms,
          str(sorted(terms)))

    print("\nReferral extraction")
    check("finds 'see NICE's guideline on X'",
          any("coeliac" in t for t in extract_referrals(COELIAC.text)),
          str(extract_referrals(COELIAC.text)))
    check("finds 'follow the recommendations in the NICE guideline on X'",
          any("hypertension" in t for t in extract_referrals(HYPERTENSION.text)),
          str(extract_referrals(HYPERTENSION.text)))
    check("no referral in plain recommendation", not extract_referrals(HBA1C.text))

    print("\nCoverage classification — the failures this was built for")
    coeliac = classify_coverage("What is the treatment for coeliac disease?", [COELIAC])
    check("coeliac treatment -> REFERRED_OUT", coeliac.level == "REFERRED_OUT",
          f"{coeliac.level}: {coeliac.explanation}")
    check("coeliac treatment is not answerable", not coeliac.answerable)

    hypertension = classify_coverage("How should hypertension be diagnosed and staged?",
                                     [HYPERTENSION])
    check("hypertension diagnosis -> REFERRED_OUT", hypertension.level == "REFERRED_OUT",
          f"{hypertension.level}: {hypertension.explanation}")

    print("\nCoverage classification — must NOT over-refuse")
    hba1c = classify_coverage("How often should HbA1c be measured?", [HBA1C])
    check("HbA1c monitoring -> COVERED", hba1c.level == "COVERED",
          f"{hba1c.level}: {hba1c.explanation}")

    metformin = classify_coverage("When should metformin be started?", [METFORMIN])
    check("metformin treatment -> COVERED", metformin.level == "COVERED",
          f"{metformin.level}: {metformin.explanation}")

    foot = classify_coverage("What antibiotics are used for a diabetic foot infection?",
                             [FOOT])
    check("foot infection -> COVERED", foot.level == "COVERED",
          f"{foot.level}: {foot.explanation}")

    # A chunk that refers out *and* gives its own recommendation must stay
    # answerable — this is the over-refusal trap.
    bp = classify_coverage("What blood pressure target applies in type 2 diabetes?",
                           [BP_RECOMMENDATION])
    check("refers out but also recommends -> COVERED", bp.level == "COVERED",
          f"{bp.level}: {bp.explanation}")

    print("\nCoverage classification — absent topics")
    absent = classify_coverage("What is the treatment for a fractured femur?", [HBA1C])
    check("unrelated topic -> NOT_COVERED", absent.level == "NOT_COVERED",
          f"{absent.level}: overlap {absent.topic_overlap}")
    check("no evidence -> NOT_COVERED",
          classify_coverage("anything", []).level == "NOT_COVERED")

    print(f"\n{len(PASSED)} passed, {len(FAILED)} failed")
    if FAILED:
        print("failed:", FAILED)
    return 0 if not FAILED else 1


if __name__ == "__main__":
    sys.exit(main())
