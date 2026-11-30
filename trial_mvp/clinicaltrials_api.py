"""Download study records from the public ClinicalTrials.gov API v2."""
from __future__ import annotations
import json
import time
from pathlib import Path
from typing import Any
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from .config import CTG_API, DATA_DIR, CONDITIONS

TIMEOUT = 45
HEADERS = {"User-Agent": "ClinicalTrialPopulationMVP/1.0 (educational research prototype)"}
_SESSION: requests.Session | None = None


def _session() -> requests.Session:
    """Shared HTTP session that retries transient API failures (429/5xx, dropped connections)."""
    global _SESSION
    if _SESSION is None:
        retry = Retry(total=5, connect=5, read=5, backoff_factor=1.0,
                      status_forcelist=(429, 500, 502, 503, 504),
                      allowed_methods=frozenset({"GET"}), respect_retry_after_header=True)
        session = requests.Session()
        session.headers.update(HEADERS)
        session.mount("https://", HTTPAdapter(max_retries=retry))
        _SESSION = session
    return _SESSION


def _api_get(params: dict) -> dict:
    response = _session().get(CTG_API, params=params, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def _get(d: dict, *path, default=None):
    cur = d
    for key in path:
        if not isinstance(cur, dict):
            return default
        cur = cur.get(key)
    return default if cur is None else cur


def _age_to_years(value):
    if not value or not isinstance(value, str):
        return None
    # API values often look like "18 Years", "6 Months", or "N/A".
    parts = value.strip().split()
    if not parts or parts[0].lower() in {"n/a", "na", "none"}:
        return None
    try:
        number = float(parts[0])
    except ValueError:
        return None
    unit = parts[1].lower() if len(parts) > 1 else "years"
    if unit.startswith("year"):
        return number
    if unit.startswith("month"):
        return number / 12
    if unit.startswith("week"):
        return number / 52.1429
    if unit.startswith("day"):
        return number / 365.25
    return None


def normalize_study(study: dict[str, Any], searched_condition: str) -> dict[str, Any]:
    ps = study.get("protocolSection", {}) or {}
    ident = ps.get("identificationModule", {}) or {}
    status = ps.get("statusModule", {}) or {}
    design = ps.get("designModule", {}) or {}
    eligibility = ps.get("eligibilityModule", {}) or {}
    conditions = ps.get("conditionsModule", {}) or {}
    arms = ps.get("armsInterventionsModule", {}) or {}
    contacts = ps.get("contactsLocationsModule", {}) or {}

    criteria = eligibility.get("eligibilityCriteria") or ""
    minimum_age = eligibility.get("minimumAge")
    maximum_age = eligibility.get("maximumAge")
    interventions = []
    for intervention in arms.get("interventions", []) or []:
        name = intervention.get("name")
        if name:
            interventions.append(name)

    return {
        "nct_id": ident.get("nctId", ""),
        "title": ident.get("briefTitle") or ident.get("officialTitle") or "Untitled study",
        "brief_summary": _get(ps, "descriptionModule", "briefSummary", default="") or "",
        "status": status.get("overallStatus", ""),
        "first_posted": _get(status, "studyFirstPostDateStruct", "date", default="") or "",
        "start_date": _get(status, "startDateStruct", "date", default="") or "",
        "study_type": design.get("studyType", ""),
        "phases": design.get("phases", []) or [],
        "conditions": conditions.get("conditions", []) or [],
        "searched_condition": searched_condition,
        "minimum_age": minimum_age,
        "maximum_age": maximum_age,
        "min_age_years": _age_to_years(minimum_age),
        "max_age_years": _age_to_years(maximum_age),
        "sex": eligibility.get("sex", "ALL") or "ALL",
        "healthy_volunteers": eligibility.get("healthyVolunteers"),
        "eligibility_criteria": criteria,
        "interventions": interventions,
        "enrollment": _get(ps, "designModule", "enrollmentInfo", "count"),
        "url": f"https://clinicaltrials.gov/study/{ident.get('nctId', '')}" if ident.get("nctId") else "",
    }


def fetch_condition(condition: str, target_count: int = 150, page_size: int = 100,
                    max_pages: int | None = None, pause_seconds: float = 0.15) -> list[dict]:
    """Fetch up to target_count records for a condition, following nextPageToken."""
    collected = []
    token = None
    pages = 0
    max_pages = max_pages if max_pages is not None else max(5, (target_count + page_size - 1) // page_size + 2)
    while len(collected) < target_count and pages < max_pages:
        params = {
            "query.cond": condition,
            "pageSize": min(max(page_size, 1), 100),
            "format": "json",
            "countTotal": "false",
        }
        if token:
            params["pageToken"] = token
        payload = _api_get(params)
        studies = payload.get("studies", []) or []
        for study in studies:
            normalized = normalize_study(study, condition)
            if normalized["nct_id"]:
                collected.append(normalized)
                if len(collected) >= target_count:
                    break
        token = payload.get("nextPageToken")
        pages += 1
        if not token or not studies:
            break
        time.sleep(pause_seconds)
    return collected


def _fetch_query_records(query: str, query_type: str, page_size: int,
                         target_count: int | None, pause_seconds: float,
                         sort: str | None = None) -> list[dict]:
    query_type = query_type.lower().strip()
    if query_type not in {"condition", "drug"}:
        raise ValueError("query_type must be 'condition' or 'drug'")
    if target_count is not None and target_count < 1:
        raise ValueError("target_count must be at least 1")
    query_field = "query.cond" if query_type == "condition" else "query.intr"
    rows: list[dict] = []
    seen: set[str] = set()
    token = None
    seen_tokens: set[str] = set()
    while True:
        params = {query_field: query, "pageSize": min(max(int(page_size), 1), 100),
                  "format": "json", "countTotal": "false"}
        if sort:
            params["sort"] = sort  # e.g. "StudyFirstPostDate:desc" for the most recent trials
        if token:
            params["pageToken"] = token
        payload = _api_get(params)
        studies = payload.get("studies", []) or []
        for study in studies:
            record = normalize_study(study, query)
            record["query_type"] = query_type
            nct_id = record.get("nct_id")
            if nct_id and nct_id not in seen:
                rows.append(record)
                seen.add(nct_id)
                if target_count is not None and len(rows) >= target_count:
                    break
        if target_count is not None and len(rows) >= target_count:
            break
        next_token = payload.get("nextPageToken")
        if not next_token or next_token in seen_tokens or not studies:
            break
        seen_tokens.add(next_token)
        token = next_token
        time.sleep(pause_seconds)

    return rows


def _save_query_results(rows: list[dict], queries: list[str], query_type: str, page_size: int) -> None:
    query_field = "query.cond" if query_type == "condition" else "query.intr"
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    (DATA_DIR / "trials.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    (DATA_DIR / "query_manifest.json").write_text(json.dumps({
        "query": queries[0] if len(queries) == 1 else ", ".join(queries),
        "queries": queries, "query_type": query_type, "query_parameter": query_field,
        "page_size": min(max(int(page_size), 1), 100), "trial_count": len(rows),
        "pagination": "nextPageToken -> pageToken",
    }, indent=2), encoding="utf-8")


def fetch_query(query: str, query_type: str = "condition", page_size: int = 100,
                target_count: int | None = None, pause_seconds: float = 0.15) -> list[dict]:
    """Fetch one condition or intervention query through all v2 pages by default."""
    query = (query or "").strip()
    if not query:
        raise ValueError("A condition or drug name is required")
    query_type = query_type.lower().strip()
    rows = _fetch_query_records(query, query_type, page_size, target_count, pause_seconds)
    _save_query_results(rows, [query], query_type, page_size)
    print(f"Saved {len(rows)} studies for {query_type} query {query!r}")
    return rows


def fetch_queries(queries: list[str], query_type: str = "condition", page_size: int = 100,
                  per_query_limit: int | None = None, pause_seconds: float = 0.15) -> list[dict]:
    """Fetch and combine multiple same-type condition or drug queries, deduplicating NCT IDs."""
    normalized_queries = list(dict.fromkeys(str(query).strip() for query in queries if str(query).strip()))
    if not normalized_queries:
        raise ValueError("At least one condition or drug name is required")
    query_type = query_type.lower().strip()
    if query_type not in {"condition", "drug"}:
        raise ValueError("query_type must be 'condition' or 'drug'")
    rows = []
    seen = set()
    by_id = {}
    for query in normalized_queries:
        print(f"Fetching all pages for {query_type} query {query!r}")
        for row in _fetch_query_records(query, query_type, page_size, per_query_limit, pause_seconds):
            nct_id = row.get("nct_id")
            if nct_id and nct_id in seen:
                existing = by_id[nct_id]
                matched = existing.setdefault("matched_queries", [existing.get("searched_condition", query)])
                if query not in matched:
                    matched.append(query)
            elif nct_id:
                row["matched_queries"] = [query]
                rows.append(row)
                seen.add(nct_id)
                by_id[nct_id] = row
    _save_query_results(rows, normalized_queries, query_type, page_size)
    print(f"Saved {len(rows)} unique studies across {len(normalized_queries)} {query_type} queries")
    return rows



def fetch_by_ids(nct_ids: list[str]) -> list[dict]:
    """Fetch exact NCT IDs for reproducible seeded evaluation examples."""
    if not nct_ids:
        return []
    result = []
    for offset in range(0, len(nct_ids), 50):
        batch = nct_ids[offset:offset + 50]
        payload = _api_get({"filter.ids": ",".join(batch), "pageSize": len(batch), "format": "json"})
        for study in payload.get("studies", []) or []:
            normalized = normalize_study(study, "seeded evaluation set")
            if normalized.get("nct_id"):
                result.append(normalized)
    return result


def fetch_all(per_condition: int = 150, refresh: bool = False) -> list[dict]:
    cache_path = DATA_DIR / "trials.json"
    if cache_path.exists() and not refresh:
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached:
                return cached
        except (json.JSONDecodeError, OSError):
            pass

    all_trials = []
    seen = set()
    for condition in CONDITIONS:
        print(f"Fetching up to {per_condition} studies for: {condition}")
        studies = fetch_condition(condition, target_count=per_condition)
        for study in studies:
            if study["nct_id"] not in seen:
                seen.add(study["nct_id"])
                all_trials.append(study)

    cache_path.write_text(json.dumps(all_trials, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(all_trials)} unique studies to {cache_path}")
    return all_trials



def fetch_requested_trials(count: int, conditions: list[str] | None = None) -> list[dict]:
    """Fetch up to count unique studies across selected conditions (API records, not patient data)."""
    if count < 1:
        raise ValueError("count must be at least 1")
    conditions = conditions or list(CONDITIONS.values())
    conditions = [c.strip() for c in conditions if c and c.strip()]
    if not conditions:
        raise ValueError("At least one condition is required")
    collected: list[dict] = []
    seen: set[str] = set()
    # Query each condition with a generous share, then fill gaps from each query as needed.
    per_condition = max(1, (count + len(conditions) - 1) // len(conditions))
    for condition in conditions:
        if len(collected) >= count:
            break
        print(f"Fetching trials for condition: {condition} (target {count} unique total)")
        for study in fetch_condition(condition, target_count=per_condition):
            nct_id = study.get("nct_id")
            if nct_id and nct_id not in seen:
                seen.add(nct_id)
                collected.append(study)
                if len(collected) >= count:
                    break
    # If overlapping condition searches yielded fewer unique trials, use each query to fill the remainder.
    if len(collected) < count:
        for condition in conditions:
            if len(collected) >= count:
                break
            for study in fetch_condition(condition, target_count=count):
                nct_id = study.get("nct_id")
                if nct_id and nct_id not in seen:
                    seen.add(nct_id)
                    collected.append(study)
                    if len(collected) >= count:
                        break
    result = collected[:count]
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    _save_query_results(result, conditions, "condition", 100)
    print(f"Saved {len(result)} unique trial records to {DATA_DIR / 'trials.json'}")
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-condition", type=int, default=150)
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    fetch_all(args.per_condition, args.refresh)
