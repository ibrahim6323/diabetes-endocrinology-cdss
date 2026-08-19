"""Coverage classification: a mention is not an answer.

The retrieval gate asks "is there similar text?". That is the wrong question.
NG17 contains the sentence *"assess for coeliac disease… see NICE's guideline on
coeliac disease"*. A query about coeliac treatment retrieves it with high
confidence, because the passage really is about coeliac disease — and answering
from it would present a screening instruction as a treatment recommendation.

This module asks the right question instead: **does the corpus provide the kind
of guidance being requested, for the topic being asked about?**

    NOT_COVERED        the topic does not appear in the retrieved evidence
    MENTIONED          the topic appears, but only in passing
    REFERRED_OUT       the corpus names the topic and explicitly directs the
                       reader to a different guideline for it
    PARTIALLY_COVERED  the topic is addressed, but not with the kind of guidance
                       asked for (e.g. assessment given, treatment requested)
    COVERED            an actionable recommendation of the requested kind exists

Only COVERED and PARTIALLY_COVERED may be answered, and PARTIALLY_COVERED must
be answered with its limitation stated.

Everything here is mechanical string analysis over retrieved text. No second
model is involved, so the check cannot invent a justification of its own.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

# --------------------------------------------------------------------- intent

class Intent(str, Enum):
    TREATMENT = "treatment"
    DIAGNOSIS = "diagnosis"
    MONITORING = "monitoring"
    DOSING = "dosing"
    REFERRAL = "referral"
    GENERAL = "general"


INTENT_PATTERNS: list[tuple[Intent, re.Pattern[str]]] = [
    (Intent.DOSING, re.compile(r"\b(dose|dosage|how much|mg\b|units?\b|titrat\w*)", re.I)),
    (Intent.TREATMENT, re.compile(
        r"\b(treat\w*|therapy|therapies|manage\w*|management|medicat\w*|drug|"
        r"prescrib\w*|regimen|control\w*|cure|start\w*|initiat\w*|begin\w*|"
        r"switch\w*|add\w*|stop\w*)\b", re.I)),
    (Intent.DIAGNOSIS, re.compile(
        r"\b(diagnos\w*|test\w*|assess\w*|investigat\w*|screen\w*|detect\w*|"
        r"confirm\w*|identif\w*)\b", re.I)),
    (Intent.MONITORING, re.compile(
        r"\b(monitor\w*|review\w*|follow[- ]up|how often|interval|frequency|"
        r"recheck|surveillance)\b", re.I)),
    (Intent.REFERRAL, re.compile(r"\b(refer\w*|when to refer|specialist)\b", re.I)),
]

# Directive verbs, grouped by the kind of guidance they express. A chunk counts
# as providing guidance of a kind only if one of these governs the topic.
DIRECTIVES: dict[Intent, re.Pattern[str]] = {
    # Trailing \w* matters: the guidelines write "starts initial therapy" and
    # "offering", so an exact-word directive list matches almost nothing.
    Intent.TREATMENT: re.compile(
        r"\b(offer|start|prescrib|giv|treat|continu|stop|switch|add|introduc|"
        r"initiat|titrat|first[- ]line|us)\w*\b", re.I),
    # NB: TREATMENT is additionally constrained by TREATMENT_OBJECT below.
    Intent.DIAGNOSIS: re.compile(
        r"\b(measur|test|assess|check|investigat|diagnos|screen|confirm|"
        r"perform|carry out|identif)\w*\b", re.I),
    Intent.MONITORING: re.compile(
        r"\b(monitor|review|repeat|recheck|reassess|follow up|"
        r"measur\w* .{0,30}(every|at)|every \d)\w*", re.I),
    Intent.DOSING: re.compile(r"\b(\d+\s?(mg|microgram|unit|ml)\b|titrate|maximum dose)", re.I),
    Intent.REFERRAL: re.compile(r"\b(refer|referral|seek advice|contact)\b", re.I),
    Intent.GENERAL: re.compile(
        r"\b(offer|consider|ensure|measure|assess|monitor|refer|advise|"
        r"discuss|explain|do not|start|introduce|use|check|review|"
        r"provide|arrange|give)\w*\b", re.I),
}

# "see the NICE guideline on X", "for guidance on X, see …"
REFERRAL_PATTERNS = [
    re.compile(r"see\s+(?:the\s+)?(?:nice[''`s]*\s+)?(?:guideline|guidance)\s+on\s+([^.;:)]{3,80})", re.I),
    re.compile(r"for\s+(?:guidance|advice|recommendations?)\s+on\s+([^,.;:]{3,80})[,\s]+see", re.I),
    re.compile(r"follow\s+(?:the\s+)?(?:recommendations?\s+in\s+)?(?:the\s+)?"
               r"(?:nice[''`s]*\s+)?guideline\s+on\s+([^.;:)]{3,80})", re.I),
    re.compile(r"(?:is|are)\s+covered\s+(?:by|in)\s+(?:the\s+)?"
               r"(?:nice[''`s]*\s+)?guideline\s+on\s+([^.;:)]{3,80})", re.I),
]

WORD_RE = re.compile(r"[a-z0-9]+")
QUESTION_STOP = frozenset("""
what how when where which who why should shall can could would will do does did
is are was were be been the a an of for in to on at from with without by and or
if my me i we you your their his her its it this that these those there here
guidance guideline guidelines recommend recommended recommendation say says
patient patients person people adult adults someone somebody
""".split())
# Words that express the *ask*, not the *topic*. Compared as stems, so one entry
# covers "measure", "measured", "measuring" and "measurement".
INTENT_WORDS = frozenset(_stem_seed for _stem_seed in """
treat treatment therapy manage management medication drug prescribe regimen
dose dosage diagnose diagnosis test assess assessment investigate investigation
screen screening monitor review follow followup interval frequency often refer
referral stage staging grade grading start starting begin initiate give given
use used recommend advise offer consider
""".split())


def _stem(word: str) -> str:
    """Crude suffix stripping — enough to match 'measured' against 'measurement'.

    A real stemmer is overkill here and would pull in a dependency; the only
    requirement is that a query's inflection matches the guideline's.
    """
    for suffix in ("ements", "ement", "ations", "ation", "ings", "ing",
                   "ies", "ied", "ed", "es", "s"):
        if len(word) - len(suffix) >= 4 and word.endswith(suffix):
            base = word[: -len(suffix)]
            return base + "y" if suffix in ("ies", "ied") else base
    return word


INTENT_STEMS = frozenset(_stem(w) for w in INTENT_WORDS)


def _same_root(a: str, b: str, min_prefix: int = 5) -> bool:
    """Whether two stems plausibly share a root.

    Suffix stripping alone leaves "diagnos" (from "diagnosed") and "diagnose"
    looking different, so a prefix relation is accepted as well.
    """
    if a == b:
        return True
    return (min(len(a), len(b)) >= min_prefix
            and (a.startswith(b) or b.startswith(a)))


def _in_set(stem: str, pool: frozenset[str] | set[str]) -> bool:
    return any(_same_root(stem, other) for other in pool)


def topic_terms(query: str) -> set[str]:
    """The subject of the question, with question words and intent words removed.

    Returned as stems so "how often is HbA1c measured" matches a guideline that
    says "measure HbA1c levels every 3 to 6 months".
    """
    words = {w for w in WORD_RE.findall(query.lower())
             if w not in QUESTION_STOP and len(w) > 2}
    stems = {_stem(w) for w in words}
    topic = {s for s in stems if not _in_set(s, INTENT_STEMS)}
    return topic or stems


def query_intent(query: str) -> Intent:
    for intent, pattern in INTENT_PATTERNS:
        if pattern.search(query):
            return intent
    return Intent.GENERAL


def extract_referrals(text: str) -> list[str]:
    """Topics the text explicitly hands off to another guideline."""
    found: list[str] = []
    for pattern in REFERRAL_PATTERNS:
        for match in pattern.finditer(text or ""):
            target = " ".join(match.group(1).split()).strip(" .,;:")
            if target and len(target) < 90:
                found.append(target)
    return found


# ------------------------------------------------------------------- verdict

@dataclass
class CoverageVerdict:
    level: str
    intent: str
    topic_terms: list[str] = field(default_factory=list)
    topic_overlap: float = 0.0
    supporting_chunks: list[str] = field(default_factory=list)
    referral_targets: list[str] = field(default_factory=list)
    explanation: str = ""

    @property
    def answerable(self) -> bool:
        return self.level in ("COVERED", "PARTIALLY_COVERED")


def _topic_presence(topic: set[str], text: str) -> float:
    """Share of topic stems present in the text, matched on stems."""
    if not topic:
        return 0.0
    words = {_stem(w) for w in WORD_RE.findall(text.lower())}
    return sum(1 for t in topic if _in_set(t, words)) / len(topic)


SENTENCE_RE = re.compile(r"(?<=[.!?;•])\s+|\n")

# Directive verbs do not identify the kind of guidance on their own: "offer an
# annual test for coeliac disease" and "offer antithyroid drugs" share the same
# verb but answer different questions. For treatment claims the sentence must
# also name something treatment-like.
TREATMENT_SPECIFIC_RE = re.compile(
    r"\b(treat\w*|prescrib\w*|titrat\w*|therapy|therapies|first[- ]line|"
    r"second[- ]line|regimen)\b", re.I)
TREATMENT_OBJECT_RE = re.compile(
    r"\b(drugs?|medicines?|medications?|therapy|therapies|treatment|regimen|"
    r"insulin|tablets?|injections?|infusion|dose|doses|agents?|inhibitors?|"
    r"antibiotics?|antithyroid|carbimazole|metformin|levothyroxine|"
    r"sulfonylurea|statins?|radioactive iodine|surgery)\b", re.I)


def _provides_guidance(text: str, topic: set[str], directive: re.Pattern[str],
                       intent: Intent = Intent.GENERAL,
                       min_topic_terms: int = 1) -> bool:
    """True when a single sentence names the topic and issues the right directive.

    Requiring co-occurrence in one sentence is what separates "offer annual
    screening for coeliac disease" (diagnosis guidance) from treatment guidance
    for coeliac disease, which the corpus does not contain. For treatment the
    sentence must also name a treatment-like object, because the verb alone is
    ambiguous.
    """
    if not topic:
        return False
    for sentence in SENTENCE_RE.split(text or ""):
        if not directive.search(sentence):
            continue
        if intent is Intent.TREATMENT and not (
                TREATMENT_SPECIFIC_RE.search(sentence)
                or TREATMENT_OBJECT_RE.search(sentence)):
            continue
        words = {_stem(w) for w in WORD_RE.findall(sentence.lower())}
        if sum(1 for t in topic if _in_set(t, words)) >= min_topic_terms:
            return True
    return False


def _referral_covers_topic(target: str, topic: set[str]) -> bool:
    """Does an explicit hand-off cover what was asked about?"""
    if not topic:
        return False
    target_words = {_stem(w) for w in WORD_RE.findall(target.lower()) if len(w) > 2}
    if not target_words:
        return False
    return sum(1 for t in topic if _in_set(t, target_words)) / len(topic) >= 0.6


def classify_coverage(query: str, chunks: list, *,
                      topic_threshold: float = 0.6,
                      mention_threshold: float = 0.3) -> CoverageVerdict:
    """Decide what kind of coverage the retrieved evidence actually provides.

    `chunks` are RetrievedChunk objects (anything with `.text`, `.chunk_id` and
    `.content_type`).
    """
    topic = topic_terms(query)
    intent = query_intent(query)
    verdict = CoverageVerdict(level="NOT_COVERED", intent=intent.value,
                              topic_terms=sorted(topic))

    if not chunks:
        verdict.explanation = "no evidence retrieved"
        return verdict

    best_overlap = 0.0
    on_topic: list = []
    for chunk in chunks:
        overlap = _topic_presence(topic, chunk.text)
        best_overlap = max(best_overlap, overlap)
        if overlap >= topic_threshold:
            on_topic.append(chunk)
    verdict.topic_overlap = round(best_overlap, 3)

    if not on_topic:
        verdict.level = "MENTIONED" if best_overlap >= mention_threshold else "NOT_COVERED"
        verdict.explanation = (
            f"topic terms {sorted(topic)} reach only {best_overlap:.0%} coverage "
            f"in the retrieved text")
        return verdict

    # Does any on-topic chunk give guidance of the kind requested?
    #
    # The directive must govern the topic in the *same sentence*. Matching
    # anywhere in the chunk is far too loose: a passage about screening for
    # coeliac disease contains "offer", which would otherwise be read as
    # treatment guidance for coeliac disease.
    directive = DIRECTIVES.get(intent, DIRECTIVES[Intent.GENERAL])
    providing = [c for c in on_topic
                 if _provides_guidance(c.text, topic, directive, intent)]
    verdict.supporting_chunks = [c.chunk_id for c in providing] or [c.chunk_id for c in on_topic]

    # Does the corpus hand this topic off to another guideline?
    referrals: list[str] = []
    for chunk in on_topic:
        for target in extract_referrals(chunk.text):
            if _referral_covers_topic(target, topic):
                referrals.append(target)
    verdict.referral_targets = sorted(set(referrals))

    if providing:
        verdict.level = "COVERED"
        verdict.explanation = (
            f"{len(providing)} chunk(s) give {intent.value} guidance on the topic")
        if verdict.referral_targets:
            verdict.explanation += (
                f"; the corpus also refers out for {verdict.referral_targets}")
        return verdict

    if verdict.referral_targets:
        verdict.level = "REFERRED_OUT"
        verdict.explanation = (
            f"the topic is named but the corpus directs the reader elsewhere for it "
            f"({', '.join(verdict.referral_targets)}), and provides no "
            f"{intent.value} guidance itself")
        return verdict

    verdict.level = "PARTIALLY_COVERED"
    verdict.explanation = (
        f"the topic is addressed, but no {intent.value} guidance was found in the "
        f"retrieved text")
    return verdict
