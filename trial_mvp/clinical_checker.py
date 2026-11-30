"""Profile applicability checker; the final Pydantic guard runs before every return."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
import re
from concurrent.futures import ThreadPoolExecutor

from .clinical_models import GROUP_NAMES, POPULATION_GROUPS, ApplicabilityDecision, EvidenceStatus, UserProfile
from .clinicaltrials_api import _age_to_years
from .config import DATA_DIR
from .eligibility_extractor import EXTRACTOR_VERSION, extract_eligibility

CACHE_PATH = DATA_DIR / "applicability_cache.sqlite3"
TRAITS = GROUP_NAMES
CLAIM_TRAIT_PATTERNS = {
    "pregnancy": re.compile(r"\b(pregnan\w*|pregnancy|expectant mothers)\b", re.I),
    "breastfeeding": re.compile(r"\b(breast.?feed\w*|lactat\w*)\b", re.I),
    "kidney_impairment": re.compile(r"\b(kidney|renal|nephropath\w*|dialysis)\b", re.I),
    "liver_impairment": re.compile(r"\b(liver|hepatic|cirrho\w*)\b", re.I),
    "allergy": re.compile(r"\b(allerg\w*|hypersensitiv\w*|anaphyla\w*)\b", re.I),
    "cancer": re.compile(
        r"\b(cancer\w*|malignan\w*|oncolog\w*|tumou?rs?|carcinoma\w*|lymphoma\w*|leuka?emia\w*)\b", re.I),
    "immunocompromised": re.compile(
        r"\b(immuno-?compromis\w*|immuno-?suppress\w*|immuno-?deficien\w*|HIV|AIDS|transplant\w*)\b", re.I),
}
# Extra guidance shown when the criteria only exclude part of a group.
CONDITIONAL_HINTS = {
    "allergy": "The exclusion names specific allergens or drug components; check whether the person is allergic to them.",
    "cancer": "The exclusion depends on the cancer's type, activity or timing; check the person's history against it.",
    "immunocompromised": "The exclusion depends on disease control or treatment (e.g. viral load, CD4 count).",
}


def _age_band(profile: UserProfile, trial: dict) -> str:
    if profile.age is None:
        return "unspecified"
    age = float(profile.age)
    minimum = _age_to_years(trial.get("minimum_age"))
    maximum = _age_to_years(trial.get("maximum_age"))
    if minimum is not None and age < minimum:
        return "below_registry_minimum"
    if maximum is not None and age > maximum:
        return "above_registry_maximum"
    if minimum is None and maximum is None:
        return "registry_age_not_stated"
    return "within_registry_range"


def _cache_key(profile: UserProfile, trial: dict, source_hash: str) -> str:
    # Deliberately no user/session/account identifier is included.
    traits = {
        "age_band": _age_band(profile, trial),
        "sex": profile.sex,
        **{name: getattr(profile, name) for name in GROUP_NAMES},
    }
    registry_fields = [trial.get("minimum_age"), trial.get("maximum_age"), trial.get("sex")]
    raw = json.dumps([EXTRACTOR_VERSION, trial.get("nct_id"), source_hash, registry_fields, traits],
                     sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _source_texts(trial: dict) -> list[str]:
    return [str(trial.get("eligibility_criteria") or ""),
            str(trial.get("minimum_age") or ""), str(trial.get("maximum_age") or ""),
            str(trial.get("sex") or "")]


def _decision(status: str, reason: str, quote: str | None, field: str | None,
              trial: dict) -> ApplicabilityDecision:
    return ApplicabilityDecision(
        status=status,
        refused=(status == "not_stated"),
        reason=reason,
        supporting_quote=quote,
        source_field=field,
        source_texts=_source_texts(trial),
    )


def _read_cache(key: str, trial: dict):
    if not CACHE_PATH.exists():
        return None
    with closing(sqlite3.connect(CACHE_PATH, timeout=30)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS profile_decisions (cache_key TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        row = conn.execute("SELECT payload FROM profile_decisions WHERE cache_key=?", (key,)).fetchone()
    if not row:
        return None
    try:
        payload = json.loads(row[0])
        payload["source_texts"] = _source_texts(trial)
        return ApplicabilityDecision.model_validate(payload)
    except Exception:
        return None


def _write_cache(key: str, decision: ApplicabilityDecision):
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(CACHE_PATH, timeout=30)) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS profile_decisions (cache_key TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        conn.execute("INSERT OR REPLACE INTO profile_decisions(cache_key,payload) VALUES (?,?)",
                     (key, decision.model_dump_json(exclude={"source_texts"})))


def _finish(decision: ApplicabilityDecision, key: str, use_cache: bool, cache_hit: bool = False) -> dict:
    if use_cache and not cache_hit:
        _write_cache(key, decision)
    # Re-validation is intentional: no branch can return an unguarded answer.
    guarded = ApplicabilityDecision.model_validate({
        **decision.model_dump(), "source_texts": decision.source_texts,
    })
    return {**guarded.model_dump(), "cache_hit": cache_hit}


def check_profile(profile: UserProfile | dict, trial: dict, use_cache: bool = True,
                  extraction=None) -> dict:
    """Return a guarded applicability status, refusing when registry evidence is insufficient."""
    profile = profile if isinstance(profile, UserProfile) else UserProfile.model_validate(profile)
    extraction = extraction or extract_eligibility(trial, use_cache=use_cache)
    key = _cache_key(profile, trial, extraction.source_hash)
    if use_cache:
        cached = _read_cache(key, trial)
        if cached:
            return _finish(cached, key, False, cache_hit=True)

    minimum = _age_to_years(trial.get("minimum_age"))
    maximum = _age_to_years(trial.get("maximum_age"))
    if profile.age is not None:
        if minimum is None and maximum is None:
            result = _decision("not_stated", "The registry does not state an age limit for this trial.",
                               None, "eligibilityModule.minimumAge/maximumAge", trial)
            return _finish(result, key, use_cache)
        if minimum is not None and profile.age < minimum:
            quote = trial.get("minimum_age")
            result = _decision("outside_range", "The profile age is below the registry minimum age.",
                               quote, "eligibilityModule.minimumAge", trial)
            return _finish(result, key, use_cache)
        if maximum is not None and profile.age > maximum:
            quote = trial.get("maximum_age")
            result = _decision("outside_range", "The profile age is above the registry maximum age.",
                               quote, "eligibilityModule.maximumAge", trial)
            return _finish(result, key, use_cache)

    trial_sex = str(trial.get("sex") or "UNKNOWN").upper()
    if profile.sex:
        if profile.sex == "UNKNOWN":
            result = _decision("not_stated", "The profile does not state a sex value that can be checked against the registry field.",
                               None, "eligibilityModule.sex", trial)
            return _finish(result, key, use_cache)
        if trial_sex == "UNKNOWN":
            result = _decision("not_stated", "The registry does not state the trial's sex eligibility.",
                               None, "eligibilityModule.sex", trial)
            return _finish(result, key, use_cache)
        if trial_sex in {"MALE", "FEMALE"} and profile.sex in {"MALE", "FEMALE"} and trial_sex != profile.sex:
            result = _decision("outside_range", "The profile sex is outside the registry's stated sex eligibility.",
                               trial.get("sex"), "eligibilityModule.sex", trial)
            return _finish(result, key, use_cache)
        if profile.sex == "OTHER" and trial_sex != "ALL":
            result = _decision("not_stated", "The registry's sex field cannot resolve this profile value.",
                               None, "eligibilityModule.sex", trial)
            return _finish(result, key, use_cache)

    checked_traits = []
    for name in TRAITS:
        if getattr(profile, name) is not True:
            continue
        checked_traits.append(name)
        group = getattr(extraction, name)
        if group.status == EvidenceStatus.EXCLUDED:
            result = _decision("excluded", f"The eligibility text explicitly excludes {name.replace('_', ' ')}.",
                               group.quote, "eligibilityModule.eligibilityCriteria", trial)
            return _finish(result, key, use_cache)
        if group.status == EvidenceStatus.CONDITIONAL:
            hint = CONDITIONAL_HINTS.get(name, "The required condition is not resolved by this profile.")
            result = _decision("not_stated", f"The criteria make {name.replace('_', ' ')} conditional. {hint}",
                               group.quote, "eligibilityModule.eligibilityCriteria", trial)
            return _finish(result, key, use_cache)
        if group.status == EvidenceStatus.NOT_STATED:
            result = _decision("not_stated", f"The registry does not state whether {name.replace('_', ' ')} is permitted.",
                               None, "eligibilityModule.eligibilityCriteria", trial)
            return _finish(result, key, use_cache)

    if profile.age is None and profile.sex is None and not checked_traits:
        result = _decision("not_stated", "No relevant population traits were supplied in the profile.",
                           None, None, trial)
        return _finish(result, key, use_cache)

    quote = None
    field = None
    if checked_traits:
        first = getattr(extraction, checked_traits[0])
        quote = first.quote
        field = "eligibilityModule.eligibilityCriteria"
    elif profile.age is not None:
        quote = trial.get("minimum_age") or trial.get("maximum_age")
        field = "eligibilityModule.minimumAge/maximumAge"
    elif profile.sex is not None:
        quote = trial.get("sex")
        field = "eligibilityModule.sex"
    result = _decision("supported", "The supplied traits are within the registry's stated eligibility fields.",
                       quote, field, trial)
    return _finish(result, key, use_cache)


TRAIT_LABELS = POPULATION_GROUPS


def claim_traits(claim: str) -> list[str]:
    """Population groups named in a free-text claim (empty when none is recognised)."""
    return [name for name, pattern in CLAIM_TRAIT_PATTERNS.items() if pattern.search(claim or "")]


def check_profile_fields(profile: dict, trial: dict) -> dict:
    """Check each supplied profile field separately and combine them into one guarded summary.

    ``profile`` uses the UserProfile keys; ``None`` means "not specified" and ``False`` means
    the person does not have the trait (so there is nothing to check for it).
    """
    checks = []
    if profile.get("age") is not None:
        checks.append({"field": "Age", "value": f"{profile['age']} years",
                       **check_profile({"age": profile["age"]}, trial)})
    if profile.get("sex") is not None:
        checks.append({"field": "Sex", "value": profile["sex"],
                       **check_profile({"sex": profile["sex"]}, trial)})
    for field, label in TRAIT_LABELS.items():
        value = profile.get(field)
        if value is None:
            checks.append({"field": label, "value": "Not specified", "status": "not_checked",
                           "reason": "No value was provided.", "supporting_quote": None,
                           "source_field": None, "refused": False})
        elif value is False:
            checks.append({"field": label, "value": "No", "status": "not_applicable",
                           "reason": "The profile does not have this trait, so it was not checked.",
                           "supporting_quote": None, "source_field": None, "refused": False})
        else:
            checks.append({"field": label, "value": "Yes", **check_profile({field: True}, trial)})

    statuses = [c["status"] for c in checks if c["status"] not in {"not_checked", "not_applicable"}]
    if not statuses:
        overall, reason = "not_stated", "No profile traits were specified for checking."
    elif "excluded" in statuses:
        overall, reason = "excluded", "At least one specified profile trait is explicitly excluded by the registry."
    elif "outside_range" in statuses:
        overall, reason = "outside_range", "At least one specified age or sex is outside the registry's stated scope."
    elif "not_stated" in statuses:
        overall, reason = "not_stated", "At least one specified profile trait cannot be resolved from the registry."
    else:
        overall, reason = "supported", "All specified profile traits are within the registry's stated eligibility fields."
    return {"status": overall, "reason": reason, "checks": checks, "refused": overall == "not_stated"}


def check_claim_trials(claim: str, evidence: list[dict], trials: list[dict] | dict[str, dict],
                       max_workers: int = 6) -> list[dict]:
    """Run the guarded rule/extractor path for each retrieved trial before claim generation."""
    matched_traits = claim_traits(claim)
    if not matched_traits:
        raise ValueError("The claim must name one of these groups: "
                         + ", ".join(label.lower() for label in TRAIT_LABELS.values()) + ".")
    cards = trials if isinstance(trials, dict) else {str(trial.get("nct_id")): trial for trial in trials}
    nct_ids = list(dict.fromkeys(str(item.get("citation", {}).get("nct_id", "")) for item in evidence))
    missing = [nct_id or "(unknown)" for nct_id in nct_ids if nct_id not in cards]
    if missing:
        raise ValueError(f"Retrieved trial {missing[0]} has no source record to check. "
                         "Rebuild the corpus with `python -m trial_mvp.cli build-corpus`.")

    def check_trial(nct_id: str) -> list[dict]:
        # Require all named groups in compound claims to pass the code checker.
        return [{"trait": trait, **check_profile({trait: True}, cards[nct_id])} for trait in matched_traits]

    # Each trial may need one Gemini call for ambiguous sentences, so check trials concurrently.
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(nct_ids) or 1))) as pool:
        decisions_by_trial = dict(zip(nct_ids, pool.map(check_trial, nct_ids)))
    return [{**item, "applicability_checks": decisions_by_trial[str(item.get("citation", {}).get("nct_id", ""))]}
            for item in evidence]
