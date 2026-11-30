"""Corpus-level shares of trials whose registry text excludes each population group."""
from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from .clinical_models import GROUP_NAMES, EvidenceStatus
from .config import OUTPUTS_DIR
from .eligibility_extractor import extract_eligibility

GROUPS = GROUP_NAMES


def build_gap_map(trials: list[dict], query: str = "", query_type: str = "condition",
                  output_dir: str | Path = OUTPUTS_DIR) -> dict:
    if not trials:
        raise ValueError("No trials available. Fetch one condition or drug first.")
    totals = {group: Counter() for group in GROUPS}
    by_query_totals: dict[str, dict[str, Counter]] = {}
    detail_rows = []
    # Extraction is cached per trial; uncached ambiguous trials make one Gemini call each.
    with ThreadPoolExecutor(max_workers=6) as pool:
        extractions = list(pool.map(extract_eligibility, trials))
    for trial, extraction in zip(trials, extractions):
        trial_queries = trial.get("matched_queries") or [trial.get("searched_condition") or query or "unspecified"]
        trial_queries = list(dict.fromkeys(str(value) for value in trial_queries if value))
        scoped_totals = [by_query_totals.setdefault(name, {group: Counter() for group in GROUPS})
                         for name in trial_queries]
        for group in GROUPS:
            evidence = getattr(extraction, group)
            totals[group][evidence.status.value] += 1
            for query_name, scoped in zip(trial_queries, scoped_totals):
                scoped[group][evidence.status.value] += 1
                detail_rows.append({
                    "query": query_name,
                    "nct_id": trial.get("nct_id"),
                    "group": group,
                    "status": evidence.status.value,
                    "quote": evidence.quote or "",
                    "url": trial.get("url", ""),
                })
    n_trials = len(trials)
    rows = []
    summary = {}
    for group in GROUPS:
        excluded = totals[group][EvidenceStatus.EXCLUDED.value]
        summary[group] = {
            "excluded_trials": excluded,
            "total_trials": n_trials,
            "share_excluded": excluded / n_trials,
            "status_counts": {status.value: totals[group][status.value] for status in EvidenceStatus},
        }
        rows.append({"scope": "overall", "query": query, "group": group, **summary[group]})
    query_summary = {}
    for query_name, group_counts in by_query_totals.items():
        query_n = sum(group_counts[GROUPS[0]].values())
        query_summary[query_name] = {"trial_count": query_n, "groups": {}}
        for group in GROUPS:
            excluded = group_counts[group][EvidenceStatus.EXCLUDED.value]
            query_summary[query_name]["groups"][group] = {
                "excluded_trials": excluded,
                "total_trials": query_n,
                "share_excluded": excluded / query_n if query_n else 0.0,
                "status_counts": {status.value: group_counts[group][status.value] for status in EvidenceStatus},
            }
            rows.append({"scope": "query", "query": query_name, "group": group,
                         **query_summary[query_name]["groups"][group]})
    result = {"query": query, "query_type": query_type, "trial_count": n_trials,
              "groups": summary, "by_query": query_summary,
              "limitations": ["Registry criteria show who could enroll, not who did.",
                              "Free-text eligibility criteria are noisy and may be incomplete."]}
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "gap_map.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(rows).to_csv(out / "gap_map.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(detail_rows).to_csv(out / "gap_map_trials.csv", index=False, encoding="utf-8-sig")
    return result
