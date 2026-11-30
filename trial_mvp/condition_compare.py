"""Compare population-group exclusion rates across conditions/drugs on equal-sized, recent samples.

Each query fetches its N most recently posted trials (ClinicalTrials.gov sort StudyFirstPostDate:desc),
so every column describes "today's trials" on the same footing. Raw records and the extraction cache
live under data/conditions/ and results under outputs/condition_comparison/, leaving the app's own
dataset and shipped cache untouched.
"""
from __future__ import annotations

import json
import re
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from . import eligibility_extractor as extractor
from .clinical_models import GROUP_NAMES, POPULATION_GROUPS, EvidenceStatus
from .clinicaltrials_api import _fetch_query_records
from .config import DATA_DIR, OUTPUTS_DIR

DEFAULT_QUERIES = [
    ("Antibiotics", "antibiotics", "drug"),
    ("Type 2 Diabetes", "Type 2 Diabetes", "condition"),
    ("Depression", "Depression", "condition"),
    ("Cancer", "Cancer", "condition"),
]
WORK_DIR = DATA_DIR / "conditions"
OUT_DIR = OUTPUTS_DIR / "condition_comparison"
SORT = "StudyFirstPostDate:desc"


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _load_or_fetch(label: str, query: str, query_type: str, per_query: int, refresh: bool) -> list[dict]:
    path = WORK_DIR / f"{_slug(label)}_trials.json"
    if path.exists() and not refresh:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if len(rows) >= per_query:
            return rows[:per_query]
    print(f"Fetching the {per_query:,} most recent {query_type} trials for {label!r}...")
    rows = _fetch_query_records(query, query_type, 100, per_query, 0.15, sort=SORT)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return rows


def compare_conditions(queries=None, per_query: int = 5000, refresh: bool = False,
                       workers: int = 6) -> dict:
    queries = queries or DEFAULT_QUERIES
    cache_path = WORK_DIR / "eligibility_cache.sqlite3"
    if not cache_path.exists() and extractor.CACHE_PATH.exists():
        # Seed from the app's cache so overlapping trials need no new Gemini calls.
        WORK_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy(extractor.CACHE_PATH, cache_path)

    summary, detail = [], []
    calls_before, failures_before = len(extractor.API_USAGE), len(extractor.LLM_FAILURES)
    for label, query, query_type in queries:
        trials = [t for t in _load_or_fetch(label, query, query_type, per_query, refresh)
                  if (t.get("eligibility_criteria") or "").strip()]
        print(f"Extracting {len(trials):,} {label} trials...")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            extractions = list(pool.map(lambda t: extractor.extract_eligibility(t, cache_path=cache_path), trials))
        dates = sorted(t.get("first_posted") or "" for t in trials if t.get("first_posted"))
        for group in GROUP_NAMES:
            counts = {status.value: 0 for status in EvidenceStatus}
            for trial, extraction in zip(trials, extractions):
                evidence = getattr(extraction, group)
                counts[evidence.status.value] += 1
                if evidence.status != EvidenceStatus.NOT_STATED:
                    detail.append({"query": label, "nct_id": trial.get("nct_id"), "group": group,
                                   "status": evidence.status.value, "quote": evidence.quote,
                                   "first_posted": trial.get("first_posted", ""), "url": trial.get("url", "")})
            n = len(trials)
            summary.append({
                "query": label, "query_type": query_type, "group": group,
                "group_label": POPULATION_GROUPS[group], "trials": n,
                **counts,
                "share_excluded": counts["excluded"] / n if n else 0.0,
                "share_excluded_or_conditional": (counts["excluded"] + counts["conditional"]) / n if n else 0.0,
                "first_posted_from": dates[0] if dates else "", "first_posted_to": dates[-1] if dates else "",
            })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(summary)
    frame.to_csv(OUT_DIR / "comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(detail).to_csv(OUT_DIR / "comparison_trials.csv", index=False, encoding="utf-8-sig")
    pivot = frame.pivot(index="group_label", columns="query", values="share_excluded")
    pivot = pivot.reindex([POPULATION_GROUPS[g] for g in GROUP_NAMES])[[q[0] for q in queries]]
    result = {
        "method": f"{per_query:,} most recently posted trials per query ({SORT}); share whose eligibility "
                  "text explicitly excludes each group (conditional/partial exclusions not counted).",
        "trials_per_query": {row["query"]: row["trials"] for row in summary if row["group"] == GROUP_NAMES[0]},
        "share_excluded": {group: {q: round(float(v), 4) for q, v in row.items()} for group, row in pivot.iterrows()},
        "posting_windows": {row["query"]: f"{_month_year(row['first_posted_from'])} – {_month_year(row['first_posted_to'])}"
                            for row in summary if row["group"] == GROUP_NAMES[0]},
        "gemini_calls": len(extractor.API_USAGE) - calls_before,
        "gemini_failures": len(extractor.LLM_FAILURES) - failures_before,
        "limitations": ["Registry criteria show who could enroll, not who did.",
                        "Rule-based extraction with Gemini for ambiguous sentences; not yet validated on hand labels.",
                        "Condition searches (query.cond) and the antibiotics drug search (query.intr) select trials differently."],
        "outputs": [str(OUT_DIR / "comparison.csv"), str(OUT_DIR / "comparison_trials.csv")],
    }
    (OUT_DIR / "comparison.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    try:
        result["chart"] = str(save_chart(result))
    except ImportError:
        result["chart"] = "skipped: pip install matplotlib to render the PNG"
    return result


# One-hue sequential ramp (light -> dark blue) and chart inks.
_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
_INK, _INK_2, _SURFACE = "#191919", "#666666", "#ffffff"
# Short chart labels. Allergy is left off the chart: nearly all allergy exclusions name a specific
# drug, so they count as conditional and an "explicitly excluded" share would understate them.
_CHART_LABELS = {"Pregnancy": "Pregnancy", "Breastfeeding": "Breastfeeding",
                 "Kidney impairment": "Kidney impairment", "Liver impairment": "Liver impairment",
                 "Cancer / malignancy": "Cancer history", "Immunocompromised (incl. HIV)": "Immunocompromised / HIV"}


def _month_year(date: str) -> str:
    import calendar
    parts = (date or "").split("-")
    return f"{calendar.month_abbr[int(parts[1])]} {parts[0]}" if len(parts) >= 2 else (parts[0] if parts else "")


def save_chart(result: dict | None = None, path: Path | None = None) -> Path:
    """Square heatmap PNG (LinkedIn-friendly) of the share of trials excluding each group."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, to_rgb
    from matplotlib.patches import Rectangle

    result = result or json.loads((OUT_DIR / "comparison.json").read_text(encoding="utf-8"))
    shares = {g: v for g, v in result["share_excluded"].items() if g in _CHART_LABELS}
    groups = list(shares)
    queries = list(next(iter(shares.values())))
    n_per = result["trials_per_query"]
    top = max(0.5, max(v for row in shares.values() for v in row.values()))
    cmap = LinearSegmentedColormap.from_list("seq_blue", _RAMP)

    fig = plt.figure(figsize=(10.8, 10.8), dpi=100, facecolor=_SURFACE)
    ax = fig.add_axes([0.30, 0.20, 0.66, 0.57])
    ax.set_xlim(0, len(queries))
    ax.set_ylim(len(groups), 0)
    ax.axis("off")
    for r, group in enumerate(groups):
        for c, query in enumerate(queries):
            value = shares[group][query]
            fill = cmap(value / top)
            # 2px surface gap between cells
            ax.add_patch(Rectangle((c + 0.02, r + 0.03), 0.96, 0.94, facecolor=fill, edgecolor="none"))
            lum = sum(w * ch for w, ch in zip((0.2126, 0.7152, 0.0722), to_rgb(fill)))
            ax.text(c + 0.5, r + 0.5, f"{value:.0%}", ha="center", va="center", fontsize=19,
                    fontweight="bold", color=_SURFACE if lum < 0.45 else _INK)
        ax.text(-0.08, r + 0.5, _CHART_LABELS[group], ha="right", va="center", fontsize=15, color=_INK)
    windows = result.get("posting_windows", {})
    for c, query in enumerate(queries):
        ax.text(c + 0.5, -0.30, query, ha="center", va="bottom", fontsize=15, fontweight="bold", color=_INK)
        if query in windows:
            ax.text(c + 0.5, -0.10, windows[query], ha="center", va="bottom", fontsize=11, color=_INK_2)

    fig.text(0.04, 0.94, "Who do clinical trials leave out?", fontsize=28, fontweight="bold", color=_INK)
    per = next(iter(n_per.values()))
    fig.text(0.04, 0.895, f"Share of the {per:,} most recently posted trials in each area whose eligibility\n"
             "criteria explicitly exclude each group", fontsize=15, color=_INK_2, va="top", linespacing=1.4)
    fig.text(0.04, 0.155, "Source: ClinicalTrials.gov API v2; dates under each area are when its trials were posted. "
             "Counts explicit\nexclusions only - partial ones (\"cancer in the past 5 years\", \"uncontrolled HIV\") "
             "are not counted. Allergy\nis not shown: nearly all allergy exclusions name a specific drug. "
             "Registry criteria show who could\nenroll, not who did.", fontsize=11.5, color=_INK_2,
             va="top", linespacing=1.5)
    fig.text(0.04, 0.035, "Clinical Trial Claim Checker · github.com/palak-oza/clinical-trial-checker",
             fontsize=11.5, color=_INK_2, fontweight="bold")

    path = path or OUT_DIR / "comparison_heatmap.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100, facecolor=_SURFACE)
    plt.close(fig)
    return path
