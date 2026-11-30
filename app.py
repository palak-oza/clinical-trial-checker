"""Streamlit UI for the Clinical Evidence Applicability Checker (research prototype)."""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import streamlit as st

from trial_mvp.clinical_checker import TRAIT_LABELS, check_claim_trials, check_profile_fields, claim_traits
from trial_mvp.clinicaltrials_api import fetch_queries, fetch_query
from trial_mvp.config import (DATA_DIR, DEFAULT_CONDITIONS, GEMINI_API_KEY, GEMINI_DAILY_LIMIT, GEMINI_MODEL,
                              OUTPUTS_DIR, PUBLIC_MODE)
from trial_mvp.dataset_pipeline import build_corpus
from trial_mvp.gap_map import build_gap_map
from trial_mvp.gemini_baseline import answer_claim_with_gemini, code_verdict
from trial_mvp.population_cards import build_cards, save_cards
from trial_mvp.retrieval import retrieve_corpus_evidence

CARDS_PATH = DATA_DIR / "population_cards.json"
TRIALS_PATH = DATA_DIR / "trials.json"
CHUNKS_PATH = DATA_DIR / "rag_chunks.jsonl"
QUERY_MANIFEST = DATA_DIR / "query_manifest.json"
CORPUS_MANIFEST = DATA_DIR / "corpus_manifest.json"
GAP_MAP_PATH = OUTPUTS_DIR / "gap_map.json"

STATUS_STYLE = {
    # status -> (label, Streamlit colour)
    "supported": ("Supported", "green"),
    "excluded": ("Excluded", "red"),
    "outside_range": ("Outside range", "orange"),
    "not_stated": ("Not stated", "gray"),
    "not_checked": ("Not checked", "gray"),
    "not_applicable": ("Not applicable", "gray"),
    "Supported": ("Supported", "green"),
    "Contradicted": ("Contradicted", "red"),
    "Mixed evidence": ("Mixed evidence", "orange"),
    "Insufficient evidence": ("Insufficient evidence", "gray"),
}


def badge(status: str) -> str:
    label, colour = STATUS_STYLE.get(status, (status.replace("_", " ").title(), "gray"))
    return f":{colour}-background[{label}]"


def _mtime(path: Path) -> float:
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_resource(show_spinner="Loading trial records...")
def load_cards(mtime: float) -> dict[str, dict]:
    """Population cards keyed by NCT ID; reloaded only when the file changes."""
    if not mtime:
        return {}
    cards = json.loads(CARDS_PATH.read_text(encoding="utf-8"))
    return {str(card.get("nct_id")): card for card in cards if card.get("nct_id")}


@st.cache_resource(show_spinner=False)
def load_trials(mtime: float) -> list[dict]:
    return json.loads(TRIALS_PATH.read_text(encoding="utf-8")) if mtime else []


@st.cache_resource
def _gemini_quota() -> dict:
    # Shared by every session in this server process; resets at UTC midnight or on restart.
    return {"lock": threading.Lock(), "day": None, "used": 0}


def _quota_today(quota: dict) -> None:
    today = datetime.now(timezone.utc).date().isoformat()
    if quota["day"] != today:
        quota["day"], quota["used"] = today, 0


def gemini_remaining() -> int | None:
    """Summaries left today, or None when unlimited."""
    if not GEMINI_DAILY_LIMIT:
        return None
    quota = _gemini_quota()
    with quota["lock"]:
        _quota_today(quota)
        return max(0, GEMINI_DAILY_LIMIT - quota["used"])


def take_gemini_quota() -> bool:
    """Reserve one Gemini summary; False when today's limit is used up."""
    if not GEMINI_DAILY_LIMIT:
        return True
    quota = _gemini_quota()
    with quota["lock"]:
        _quota_today(quota)
        if quota["used"] >= GEMINI_DAILY_LIMIT:
            return False
        quota["used"] += 1
        return True


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    except (OSError, json.JSONDecodeError):
        return {}


def dataset_label(query_info: dict) -> str:
    queries = query_info.get("queries") or ([query_info["query"]] if query_info.get("query") else [])
    return ", ".join(queries) if queries else "your dataset"


def default_claim(query_info: dict) -> str:
    topic = dataset_label(query_info)
    if topic == "your dataset":
        return "These trials include pregnant women."
    noun = "Trials of" if query_info.get("query_type") == "drug" else "Trials for"
    return f"{noun} {topic} include pregnant women."


def render_check(check: dict, title: str) -> None:
    st.markdown(f"**{title}** {badge(check['status'])}")
    st.caption(check.get("reason", ""))
    if check.get("supporting_quote"):
        st.markdown(f"> {check['supporting_quote']}")


# --------------------------------------------------------------------------- page setup
st.set_page_config(page_title="Clinical Trial Claim Checker", page_icon="🧪", layout="wide")

query_info = read_json(QUERY_MANIFEST)
corpus_info = read_json(CORPUS_MANIFEST)
cards_by_id = load_cards(_mtime(CARDS_PATH))
has_corpus = CHUNKS_PATH.exists() and bool(cards_by_id)

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Dataset")
    if has_corpus:
        st.markdown(f"**{dataset_label(query_info)}**  \n"
                    f"{query_info.get('query_type', 'condition').title()} search")
        c1, c2 = st.columns(2)
        c1.metric("Trials", f"{len(cards_by_id):,}")
        c2.metric("Passages", f"{corpus_info.get('rag_chunk_count', 0):,}")
        index = corpus_info.get("vector_index", {})
        if not index.get("vector_index_built", False):
            st.error("Vector index missing. Run `python -m trial_mvp.cli build-index`.")
    else:
        st.warning("No dataset loaded." if PUBLIC_MODE else "No dataset yet. Fetch one below.")

    st.header("Gemini")
    remaining = gemini_remaining()
    if not GEMINI_API_KEY:
        st.info("No `GEMINI_API_KEY` configured. Code checks still run; the written summary is skipped.")
    elif remaining == 0:
        st.warning("Today's Gemini summary limit is used up. Code checks and verdicts still work.")
    else:
        st.success(f"Connected · `{GEMINI_MODEL}`")
        if remaining is not None:
            st.caption(f"{remaining} of {GEMINI_DAILY_LIMIT} summaries left today (shared by all visitors).")

    fetch_box = None if PUBLIC_MODE else st.expander("Fetch a new dataset", expanded=not has_corpus)
    if PUBLIC_MODE:
        st.caption("Public demo: the dataset is read-only.")
    if fetch_box is not None:
        with fetch_box:
            with st.form("fetch_query"):
                query_mode = st.selectbox("Search", ["Project conditions", "One condition", "One drug"])
                conditions = st.multiselect("Conditions (project mode)", DEFAULT_CONDITIONS, default=DEFAULT_CONDITIONS)
                single = st.text_input("Condition or drug (single mode)", placeholder="e.g. asthma or amoxicillin")
                limit = st.number_input("Max trials per query (0 = all pages)", min_value=0, value=0, step=100)
                fetch_submitted = st.form_submit_button("Fetch and build corpus", type="primary")
            if fetch_submitted:
                if query_mode == "Project conditions":
                    values, query_type = [v.strip() for v in conditions if v.strip()], "condition"
                else:
                    values = [single.strip()] if single.strip() else []
                    query_type = "condition" if query_mode == "One condition" else "drug"
                if not values:
                    st.warning("Choose or enter at least one condition or drug.")
                else:
                    with st.spinner("Downloading from ClinicalTrials.gov and building the search index..."):
                        try:
                            cap = int(limit) or None
                            trials = (fetch_queries(values, query_type=query_type, per_query_limit=cap)
                                      if len(values) > 1 else
                                      fetch_query(values[0], query_type=query_type, target_count=cap))
                            save_cards(build_cards(trials))
                            build_corpus(DATA_DIR)
                        except Exception as exc:  # network / model download failures
                            st.error(f"Fetch failed: {exc}")
                        else:
                            for key in ("claim_analysis", "profile_decision", "gap_map_result"):
                                st.session_state.pop(key, None)
                            st.rerun()

    st.divider()
    st.caption("Research prototype. Registry text shows who *could* enroll, not who did. "
               "Not medical advice or a clinical eligibility decision.")

# --------------------------------------------------------------------------- main
st.title("Clinical Trial Claim Checker")
st.caption("Retrieve ClinicalTrials.gov eligibility text, check it with quote-validated rules, "
           "then (optionally) let Gemini summarise the checked evidence.")

if not has_corpus:
    st.info("Fetch a condition or drug dataset from the sidebar to get started.")
    st.stop()

GROUP_LIST_TEXT = ", ".join(f"**{label.lower()}**" for label in TRAIT_LABELS.values())

tab_claim, tab_profile, tab_gap = st.tabs(["Check a claim", "Check a profile against one trial", "Population gap map"])

# --------------------------------------------------------------------------- claim tab
with tab_claim:
    with st.form("claim_search"):
        claim = st.text_area("Claim to check", value=default_claim(query_info), height=80,
                             help="Name at least one group: " + GROUP_LIST_TEXT.replace("**", "") + ".")
        c1, c2 = st.columns([3, 1])
        top_k = c1.slider("Trials to retrieve", min_value=3, max_value=25, value=10)
        llm_available = bool(GEMINI_API_KEY) and gemini_remaining() != 0
        use_llm = c2.toggle("Gemini summary", value=llm_available, disabled=not llm_available)
        submitted = st.form_submit_button("Check claim", type="primary")

    if submitted:
        claim_value = claim.strip()
        traits = claim_traits(claim_value)
        if not claim_value:
            st.warning("Enter a claim to check.")
        elif not traits:
            st.warning(f"The checker understands these groups: {GROUP_LIST_TEXT}. "
                       "Mention at least one in the claim.")
        else:
            analysis = {"claim": claim_value, "traits": traits, "evidence": [], "answer": None,
                        "error": None, "llm_error": None}
            with st.status("Checking claim...", expanded=False) as status:
                try:
                    status.update(label="Searching trial passages...")
                    evidence = retrieve_corpus_evidence(claim_value, DATA_DIR, top_k=top_k, chunks_per_trial=2)
                    status.update(label=f"Running code checks on {len({e['citation']['nct_id'] for e in evidence})} trials...")
                    analysis["evidence"] = check_claim_trials(claim_value, evidence, cards_by_id)
                    if use_llm and GEMINI_API_KEY and analysis["evidence"]:
                        if not take_gemini_quota():
                            analysis["llm_error"] = ("today's shared summary limit is used up. "
                                                     "The verdict above comes from the code checks and is unaffected.")
                        else:
                            status.update(label="Asking Gemini to summarise the checked evidence...")
                            try:
                                analysis["answer"] = answer_claim_with_gemini(claim_value, analysis["evidence"], DATA_DIR)
                            except Exception as exc:
                                analysis["llm_error"] = str(exc)
                    status.update(label="Done", state="complete")
                except Exception as exc:
                    analysis["error"] = str(exc)
                    status.update(label="Failed", state="error")
            st.session_state["claim_analysis"] = analysis

    analysis = st.session_state.get("claim_analysis")
    if analysis:
        if analysis["error"]:
            st.error(analysis["error"])
        elif not analysis["evidence"]:
            st.warning("No relevant eligibility passages were retrieved. That does not show the claim is false.")
        else:
            evidence = analysis["evidence"]
            verdicts = code_verdict(evidence)
            answer = analysis["answer"]
            groups = ", ".join(TRAIT_LABELS[t].lower() for t in analysis["traits"])

            st.subheader(f"Verdict: {badge(verdicts['overall_verdict'])}")
            st.caption(f"Checked group(s): {groups}. The verdict comes from code checks, not from Gemini.")
            counts = verdicts["trial_counts"]
            m = st.columns(4)
            m[0].metric("Supported", counts["Supported"])
            m[1].metric("Contradicted", counts["Contradicted"])
            m[2].metric("Mixed", counts["Mixed evidence"])
            m[3].metric("Insufficient", counts["Insufficient evidence"])

            if answer:
                with st.container(border=True):
                    st.markdown("**Gemini summary**")
                    st.write(answer["answer"])
                    if answer.get("llm_suggested_verdict") and answer["llm_suggested_verdict"] != answer["overall_verdict"]:
                        st.caption(f"Gemini suggested “{answer['llm_suggested_verdict']}”; "
                                   f"overridden by the code checks.")
                    st.caption(f"{answer['model']} · {answer['elapsed_seconds']} s")
            elif analysis.get("llm_error"):
                st.error(f"Gemini could not write a summary: {analysis['llm_error']}")

            # One row per trial, in retrieval order.
            by_trial: dict[str, list[dict]] = {}
            for item in evidence:
                by_trial.setdefault(item["citation"]["nct_id"], []).append(item)
            reasons = {a["nct_id"]: a for a in (answer or {}).get("assessments", [])}

            table = []
            st.subheader("Trials")
            for nct_id, items in by_trial.items():
                first = items[0]
                verdict = verdicts["trial_verdicts"].get(nct_id, "Insufficient evidence")
                checks = first.get("applicability_checks", [])
                table.append({"nct_id": nct_id, "title": first["citation"]["title"], "verdict": verdict,
                              **{f"{c['trait']}_status": c["status"] for c in checks},
                              **{f"{c['trait']}_quote": c.get("supporting_quote") or "" for c in checks},
                              "similarity": max(i["retrieval_score"] for i in items),
                              "url": first["citation"]["url"]})
                with st.expander(f"{nct_id} · {first['citation']['title']}  —  {STATUS_STYLE[verdict][0]}"):
                    ctx = first.get("study_context", {})
                    st.caption(f"Conditions: {ctx.get('conditions') or 'not stated'} · "
                               f"Interventions: {ctx.get('interventions') or 'not stated'} · "
                               f"Similarity: {max(i['retrieval_score'] for i in items)}")
                    for check in checks:
                        render_check(check, TRAIT_LABELS[check["trait"]])
                    assessment = reasons.get(nct_id)
                    if assessment and assessment.get("reason"):
                        st.markdown(f"**Gemini note:** {assessment['reason']}")
                        if assessment.get("evidence_quote") and not assessment.get("quote_exact_match"):
                            st.caption("⚠ Gemini's quote was not found verbatim in the source; review manually.")
                    st.markdown("**Retrieved passages**")
                    for item in items:
                        st.code(item["quote"], language=None, wrap_lines=True)
                    st.markdown(f"[Open on ClinicalTrials.gov]({first['citation']['url']})")

            st.download_button("Download results (CSV)", pd.DataFrame(table).to_csv(index=False).encode("utf-8-sig"),
                               file_name="claim_check_results.csv", mime="text/csv")
            st.caption("Exact-quote matching confirms the text is present, not that it proves the conclusion.")

# --------------------------------------------------------------------------- profile tab
with tab_profile:
    search = st.text_input("Find a trial", placeholder="NCT ID or words from the title")
    needle = search.strip().lower()
    matches = [nct for nct, card in cards_by_id.items()
               if not needle or needle in nct.lower() or needle in str(card.get("title", "")).lower()]
    if not matches:
        st.info("No trials match that search.")
    else:
        shown = matches[:500]
        if len(matches) > len(shown):
            st.caption(f"Showing the first {len(shown)} of {len(matches):,} matches; refine the search to narrow it.")
        selected_nct = st.selectbox("Trial", shown,
                                    format_func=lambda n: f"{n} — {cards_by_id[n].get('title') or 'Untitled study'}")
        card = cards_by_id[selected_nct]
        st.caption(f"Registry: age {card.get('minimum_age') or 'not stated'} – {card.get('maximum_age') or 'not stated'} · "
                   f"sex {card.get('sex') or 'not stated'} · status {card.get('status') or 'unknown'}")

        with st.form("profile_check"):
            c1, c2 = st.columns(2)
            age = c1.number_input("Age in years (0 = not specified)", min_value=0, max_value=120, value=55)
            sex = c2.selectbox("Sex", ["Not specified", "MALE", "FEMALE", "OTHER", "UNKNOWN"])
            trait_inputs = {}
            st.caption("Health traits — “No” skips the check; “Yes” checks the trial's criteria.")
            items = list(TRAIT_LABELS.items())
            for row_start in range(0, len(items), 4):
                cols = st.columns(4)
                for col, (field, label) in zip(cols, items[row_start:row_start + 4]):
                    trait_inputs[field] = col.selectbox(label, ["Not specified", "Yes", "No"], key=f"trait_{field}")
            profile_submitted = st.form_submit_button("Check applicability", type="primary")

        if profile_submitted:
            profile = {"age": int(age) or None, "sex": None if sex == "Not specified" else sex}
            for field, value in trait_inputs.items():
                profile[field] = None if value == "Not specified" else value == "Yes"
            try:
                st.session_state["profile_decision"] = (selected_nct, check_profile_fields(profile, card))
            except Exception as exc:
                st.error(str(exc))

        saved = st.session_state.get("profile_decision")
        if saved and saved[0] == selected_nct:
            decision = saved[1]
            st.subheader(f"Decision: {badge(decision['status'])}")
            st.write(decision["reason"])
            for check in decision["checks"]:
                if check["status"] != "not_checked":
                    render_check(check, f"{check['field']} — {check['value']}")
            st.markdown(f"[Open on ClinicalTrials.gov]({card.get('url', '')})")

# --------------------------------------------------------------------------- gap map tab
with tab_gap:
    st.write("Share of fetched trials whose eligibility text explicitly excludes each population group.")
    trials_mtime = _mtime(TRIALS_PATH)
    if "gap_map_result" not in st.session_state:
        previous = read_json(GAP_MAP_PATH)
        if previous and previous.get("trial_count") == len(load_trials(trials_mtime)):
            st.session_state["gap_map_result"] = previous
    if PUBLIC_MODE:
        if "gap_map_result" not in st.session_state:
            st.info("The gap map hasn't been built for this dataset yet.")
    elif st.button("Build / refresh gap map", disabled=not trials_mtime):
        with st.spinner("Extracting eligibility evidence across all fetched trials (cached after the first run)..."):
            try:
                st.session_state["gap_map_result"] = build_gap_map(
                    load_trials(trials_mtime), query_info.get("query", ""), query_info.get("query_type", "condition"))
            except Exception as exc:
                st.error(str(exc))

    gap = st.session_state.get("gap_map_result")
    if gap:
        def gap_frame(groups: dict) -> pd.DataFrame:
            return pd.DataFrame([{"Population group": TRAIT_LABELS.get(g, g),
                                  "Share excluded": v["share_excluded"],
                                  "Excluded": v["excluded_trials"], "Trials": v["total_trials"],
                                  **{k.replace("_", " ").title(): n for k, n in v["status_counts"].items()}}
                                 for g, v in groups.items()])

        overall = gap_frame(gap["groups"])
        st.bar_chart(overall.set_index("Population group")["Share excluded"], horizontal=True,
                     y_label="", x_label="Share of trials that explicitly exclude the group")
        st.dataframe(overall, hide_index=True,
                     column_config={"Share excluded": st.column_config.ProgressColumn(
                         format="percent", min_value=0.0, max_value=1.0)})
        if len(gap.get("by_query", {})) > 1:
            st.subheader("By query")
            for name, result in gap["by_query"].items():
                st.markdown(f"**{name}** — {result['trial_count']:,} trials")
                st.dataframe(gap_frame(result["groups"]), hide_index=True,
                             column_config={"Share excluded": st.column_config.ProgressColumn(
                                 format="percent", min_value=0.0, max_value=1.0)})
        detail = OUTPUTS_DIR / "gap_map_trials.csv"
        if detail.exists():
            st.download_button("Download per-trial evidence (CSV)", detail.read_bytes(),
                               file_name="gap_map_trials.csv", mime="text/csv")
        for limitation in gap.get("limitations", []):
            st.caption(limitation)
