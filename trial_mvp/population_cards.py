"""Build structured population cards and retain exact source sentences for keyword flags."""
from __future__ import annotations
import json
import re
from pathlib import Path
from .config import DATA_DIR

FLAG_PATTERNS = {
    "pregnancy": [
        r"\bpregnan(?:t|cy)\b", r"\bgestation(?:al)?\b", r"\bfetal\b", r"\bfetus\b",
    ],
    "breastfeeding": [r"\bbreast.?feed(?:ing)?\b", r"\blactat(?:ing|ion)\b"],
    "kidney_disease": [
        r"\brenal impairment\b", r"\brenal insufficien(?:cy|t)\b", r"\bkidney disease\b",
        r"\bchronic kidney disease\b", r"\bnephropathy\b", r"\beGFR\b",
    ],
    "liver_disease": [
        r"\bhepatic impairment\b", r"\bliver disease\b", r"\bhepatitis\b",
        r"\bcirrhosis\b", r"\bALT\b", r"\bAST\b",
    ],
    "cardiovascular_disease": [
        r"\bcardiovascular disease\b", r"\bheart failure\b", r"\bmyocardial infarction\b",
        r"\bcoronary artery disease\b",
    ],
    "cancer": [r"\bmalignan(?:cy|t)\b", r"\bcancer\b", r"\bneoplasm\b", r"\boncolog(?:y|ical)\b"],
    "immunocompromised": [
        r"\bimmunocompromis(?:ed|e)\b", r"\bimmunosuppress(?:ed|ion)\b",
        r"\bHIV\b", r"\bimmune deficiency\b",
    ],
    "allergy": [r"\ballerg(?:y|ic|ies)\b", r"\bhypersensitivity\b", r"\banaphylaxis\b"],
    "smoking": [r"\bsmok(?:er|ing)\b", r"\btobacco\b", r"\bvaping\b"],
    "obesity": [r"\bobes(?:e|ity)\b", r"\bBMI\b", r"\bbody mass index\b"],
    "cognitive_impairment": [
        r"\bdementia\b", r"\bcognitive impairment\b", r"\bAlzheimer'?s\b",
        r"\bmental incapacity\b",
    ],
    "substance_use": [
        r"\bsubstance abuse\b", r"\bsubstance use disorder\b", r"\balcohol abuse\b",
        r"\bdrug abuse\b",
    ],
}

NEGATION_PATTERNS = [
    r"\bnot excluded\b", r"\bwill not be excluded\b", r"\bno exclusion\b",
    r"\bwithout excluding\b", r"\bnot an exclusion\b", r"\bmay participate\b",
    r"\bare eligible\b", r"\bwill be eligible\b",
]

def split_sentences(text: str) -> list[str]:
    if not text:
        return []
    # Eligibility criteria often use bullets/newlines; keep each bullet as a candidate sentence.
    chunks = re.split(r"[\r\n]+|(?<=[.!?])\s+", text)
    return [re.sub(r"^\s*[-*•\d.)]+\s*", "", c).strip() for c in chunks if c.strip()]


def find_flag_evidence(criteria: str) -> dict:
    evidence = {}
    for flag, patterns in FLAG_PATTERNS.items():
        hits = []
        for sentence in split_sentences(criteria):
            if any(re.search(p, sentence, re.I) for p in patterns):
                hits.append({
                    "sentence": sentence[:700],
                    "possible_negation": any(re.search(n, sentence, re.I) for n in NEGATION_PATTERNS),
                    "matched_patterns": [p for p in patterns if re.search(p, sentence, re.I)],
                })
        if hits:
            evidence[flag] = hits
    return evidence


def build_card(trial: dict) -> dict:
    criteria = trial.get("eligibility_criteria", "") or ""
    return {
        "nct_id": trial.get("nct_id"),
        "title": trial.get("title"),
        "url": trial.get("url"),
        "searched_condition": trial.get("searched_condition"),
        "conditions": trial.get("conditions", []),
        "status": trial.get("status"),
        "study_type": trial.get("study_type"),
        "phases": trial.get("phases", []),
        "minimum_age": trial.get("minimum_age"),
        "maximum_age": trial.get("maximum_age"),
        "min_age_years": trial.get("min_age_years"),
        "max_age_years": trial.get("max_age_years"),
        "sex": trial.get("sex", "ALL"),
        "healthy_volunteers": trial.get("healthy_volunteers"),
        "interventions": trial.get("interventions", []),
        "eligibility_criteria": criteria,
        "flag_evidence": find_flag_evidence(criteria),
    }


def build_cards(trials: list[dict]) -> list[dict]:
    return [build_card(t) for t in trials]


def save_cards(cards: list[dict], path: Path | None = None):
    path = path or (DATA_DIR / "population_cards.json")
    path.write_text(json.dumps(cards, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(cards)} population cards to {path}")


if __name__ == "__main__":
    from .clinicaltrials_api import fetch_all
    trials = fetch_all()
    save_cards(build_cards(trials))
