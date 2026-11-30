"""Transparent rule-based checker. Research prototype only; not clinical advice."""
from __future__ import annotations
import re
from .config import LABELS
from .population_cards import FLAG_PATTERNS, split_sentences

CLAIM_FLAG_ALIASES = {
    "pregnancy": ["pregnant", "pregnancy", "pregnant women", "pregnant people"],
    "breastfeeding": ["breastfeeding", "breast-feeding", "lactating"],
    "kidney_disease": ["kidney disease", "renal disease", "renal impairment", "chronic kidney disease"],
    "liver_disease": ["liver disease", "hepatic impairment", "cirrhosis", "hepatitis"],
    "cardiovascular_disease": ["heart failure", "cardiovascular disease", "coronary artery disease"],
    "cancer": ["cancer", "malignancy", "malignant disease"],
    "immunocompromised": ["immunocompromised", "immunosuppressed", "HIV"],
    "allergy": ["allergy", "allergic", "hypersensitivity"],
    "smoking": ["smoker", "smoking", "tobacco"],
    "obesity": ["obesity", "obese", "high BMI"],
    "cognitive_impairment": ["dementia", "cognitive impairment", "Alzheimer's"],
    "substance_use": ["substance use disorder", "substance abuse", "alcohol abuse"],
}
NEGATION = re.compile(
    r"\b(not excluded|will not be excluded|no exclusion|without excluding|not an exclusion|"
    r"may participate|are eligible|will be eligible|does not exclude|not prohibited)\b", re.I
)
EXCLUSION_CONTEXT = re.compile(r"\b(exclud\w*|ineligib\w*|not eligible|must not|cannot|contraindicat\w*|prohibit\w*)\b", re.I)

def _claim_age_range(claim: str):
    c = claim.lower()
    patterns = [
        (r"\b(?:aged?|ages?)\s*(\d{1,3})\s*(?:-|to|through)\s*(\d{1,3})\b", "range"),
        (r"\bbetween\s+(\d{1,3})\s+and\s+(\d{1,3})\s+years?\b", "range"),
        (r"\b(?:over|older than|above|aged over)\s*(\d{1,3})\b", "over"),
        (r"\b(?:under|younger than|below)\s*(\d{1,3})\b", "under"),
        (r"\b(?:at least|minimum age(?: of)?)\s*(\d{1,3})\b", "atleast"),
        (r"\b(?:up to|at most|maximum age(?: of)?)\s*(\d{1,3})\b", "upto"),
    ]
    for pattern, kind in patterns:
        m = re.search(pattern, c)
        if m:
            return (kind, int(m.group(1)), int(m.group(2)) if kind == "range" else None)
    return None


def _age_outside(card: dict, age_info):
    if not age_info:
        return None
    lo = card.get("min_age_years")
    hi = card.get("max_age_years")
    kind, a, b = age_info
    if kind == "range":
        return (lo is not None and a < lo) or (hi is not None and b > hi)
    if kind == "over":
        return hi is not None and a >= hi
    if kind == "under":
        return lo is not None and a <= lo
    if kind == "atleast":
        return hi is not None and a > hi
    if kind == "upto":
        return lo is not None and a < lo
    return None


def _claim_mentions_flag(claim: str):
    lower = claim.lower()
    result = []
    for flag, aliases in CLAIM_FLAG_ALIASES.items():
        if any(alias.lower() in lower for alias in aliases):
            result.append(flag)
    return result


def _explicit_exclusion(card: dict, flag: str):
    criteria = card.get("eligibility_criteria", "") or ""
    candidates = []
    for sentence in split_sentences(criteria):
        if not any(re.search(p, sentence, re.I) for p in FLAG_PATTERNS.get(flag, [])):
            continue
        if NEGATION.search(sentence):
            continue
        if EXCLUSION_CONTEXT.search(sentence):
            candidates.append(sentence)
        else:
            # Many registry criteria put exclusion headings on their own line and then list a condition.
            if re.search(r"\b(exclusion criteria|excluded from the study|will be excluded|are excluded)\b", criteria, re.I):
                candidates.append(sentence)
    return candidates[0] if candidates else None


def check_claim(card: dict, claim: str, profile: dict | None = None) -> dict:
    evidence = []
    reasons = []
    label = "Not stated"
    age_info = _claim_age_range(claim)
    age_outside = _age_outside(card, age_info)
    lower = claim.lower()

    sex = str(card.get("sex") or "ALL").upper()
    claim_women = bool(re.search(r"\b(women|woman|female|females)\b", lower))
    claim_men = bool(re.search(r"\b(men|man|male|males)\b", lower))
    sex_outside = (sex == "MALE" and claim_women) or (sex == "FEMALE" and claim_men)

    if age_outside is True:
        label = "Outside range"
        reasons.append("AGE_OUTSIDE_TRIAL_RANGE")
        evidence.append({
            "source": "ClinicalTrials.gov structured age fields",
            "quote": f"Trial age range: minimum={card.get('minimum_age') or 'not stated'}, maximum={card.get('maximum_age') or 'not stated'}.",
        })
    if sex_outside:
        label = "Outside range"
        reasons.append("SEX_OUTSIDE_TRIAL_RANGE")
        evidence.append({
            "source": "ClinicalTrials.gov structured sex field",
            "quote": f"Trial sex eligibility field: {sex}.",
        })

    for flag in _claim_mentions_flag(claim):
        quote = _explicit_exclusion(card, flag)
        if quote:
            label = "Explicitly excluded"
            reasons.append(f"EXPLICIT_EXCLUSION_{flag.upper()}")
            evidence.append({"source": "Eligibility criteria text", "quote": quote, "flag": flag})

    if label == "Not stated":
        # Only call a claim supported when the population dimension is consistent with the structured scope
        # and the claim's key topic appears in trial conditions or criteria. Avoid inferring treatment efficacy.
        dimension_found = bool(age_info or claim_women or claim_men or _claim_mentions_flag(claim))
        condition_text = " ".join(card.get("conditions", []) or []).lower()
        title_text = (card.get("title") or "").lower()
        topic_found = any(term in condition_text + " " + title_text for term in
                          ["diabetes", "hypertension", "depression", "blood pressure"])
        if dimension_found and not age_outside and not sex_outside and topic_found:
            # If the claim mentions an exclusion flag but no explicit exclusion was found, don't assume supported.
            if not _claim_mentions_flag(claim):
                label = "Supported"
                reasons.append("POPULATION_WITHIN_STRUCTURED_SCOPE")
                evidence.append({
                    "source": "ClinicalTrials.gov structured fields",
                    "quote": f"Age: {card.get('minimum_age') or 'not stated'} to {card.get('maximum_age') or 'not stated'}; sex: {sex}.",
                })
            else:
                label = "Not stated"
                reasons.append("NO_CLEAR_EXCLUSION_OR_INCLUSION_EVIDENCE")
        else:
            reasons.append("INSUFFICIENT_POPULATION_EVIDENCE")

    return {
        "label": label,
        "reason_codes": sorted(set(reasons)),
        "evidence": evidence,
        "claim": claim,
        "nct_id": card.get("nct_id"),
        "title": card.get("title"),
        "warning": "Eligibility criteria describe intended enrollment, not treatment effectiveness or an individual's medical suitability.",
    }


def patient_profile_claim(profile: dict) -> str:
    pieces = []
    if profile.get("age") not in (None, ""):
        pieces.append(f"person aged {profile['age']} years")
    if profile.get("sex"):
        pieces.append(str(profile["sex"]).lower())
    for field, label in [
        ("pregnancy", "pregnant"), ("breastfeeding", "breastfeeding"),
        ("kidney_disease", "kidney disease"), ("liver_disease", "liver disease"),
        ("cardiovascular_disease", "cardiovascular disease"), ("cancer", "cancer"),
        ("immunocompromised", "immunocompromised"), ("allergy", "allergy"),
        ("smoking", "smoking"), ("obesity", "obesity"),
        ("cognitive_impairment", "cognitive impairment"), ("substance_use", "substance use disorder"),
    ]:
        if profile.get(field):
            pieces.append(label)
    if profile.get("conditions"):
        pieces.append("conditions: " + ", ".join(profile["conditions"]))
    return "Claim about " + ", ".join(pieces) if pieces else "No population details provided"
