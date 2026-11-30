"""Command-line entry points."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from .config import DATA_DIR
from .clinicaltrials_api import fetch_all, fetch_requested_trials, fetch_query, fetch_queries
from .population_cards import build_cards, save_cards
from .checker import check_claim
from .similarity import rank_similar_trials
from .evaluation import run_benchmark, evaluate_hand_labels, run_injection_tests, evaluate_quote_grounding
from .cache import cache_stats
from .dataset_pipeline import build_corpus, label_downloaded_data
from .retrieval import retrieve_corpus_evidence
from .vector_store import build_vector_index, vector_stats
from .eligibility_extractor import extract_eligibility
from .clinical_checker import check_profile
from .clinical_models import GROUP_NAMES
from .gap_map import build_gap_map
from .evaluation_harness import prepare_golden_template, run_evaluation, run_guard_red_team


def load_cards():
    path = DATA_DIR / "population_cards.json"
    if not path.exists():
        raise FileNotFoundError("Population cards missing. Run: python -m trial_mvp.cli fetch")
    return json.loads(path.read_text(encoding="utf-8"))


def command_fetch(args):
    count = args.count
    if count is None:
        raw = input("How many unique ClinicalTrials.gov trial IDs should be downloaded? [100]: ").strip()
        count = int(raw or "100")
    conditions = args.condition or ["Type 2 Diabetes", "Hypertension", "Depression"]
    trials = fetch_requested_trials(count=count, conditions=conditions)
    cards = build_cards(trials)
    save_cards(cards)
    manifest = build_corpus(DATA_DIR)
    print(json.dumps({"downloaded_trials": len(trials), "corpus": manifest}, indent=2))


def command_fetch_query(args):
    trials = fetch_query(args.query, query_type=args.type, target_count=args.limit, page_size=100)
    cards = build_cards(trials)
    save_cards(cards)
    manifest = build_corpus(DATA_DIR)
    print(json.dumps({"query": args.query, "query_type": args.type,
                      "downloaded_trials": len(trials), "corpus": manifest}, indent=2))


def command_fetch_conditions(args):
    conditions = args.condition or ["Type 2 Diabetes", "Hypertension", "Depression"]
    trials = fetch_queries(conditions, query_type="condition", per_query_limit=args.limit, page_size=100)
    save_cards(build_cards(trials))
    manifest = build_corpus(DATA_DIR)
    print(json.dumps({"queries": conditions, "query_type": "condition",
                      "downloaded_trials": len(trials), "corpus": manifest}, indent=2))


def command_build_corpus(args):
    print(json.dumps(build_corpus(args.data_dir), indent=2))


def command_build_index(args):
    folder = Path(args.data_dir).expanduser().resolve()
    result = build_vector_index(folder / "rag_chunks.jsonl", chroma_path=folder / "chroma_db", rebuild=True)
    print(json.dumps(result, indent=2))


def command_label_data(args):
    data_dir = args.data_dir
    if not data_dir:
        data_dir = input("Path to downloaded trial data folder [data]: ").strip() or "data"
    print(json.dumps(label_downloaded_data(
        data_dir, args.max_trials, args.examples_per_trial, args.model,
        split=args.split, resume=args.resume), indent=2, ensure_ascii=False))


def command_retrieve_corpus(args):
    results = retrieve_corpus_evidence(args.query, args.data_dir, top_k=args.top_k,
                                       chunks_per_trial=args.chunks_per_trial)
    print(json.dumps({"query": args.query, "retrieved_passages": len(results), "results": results},
                     indent=2, ensure_ascii=False))


def command_extract_trial(args):
    cards = load_cards()
    card = next((c for c in cards if str(c.get("nct_id", "")).lower() == args.nct_id.lower()), None)
    if not card:
        raise SystemExit(f"Trial {args.nct_id} not found in local cards.")
    print(extract_eligibility(card, use_cache=not args.no_cache).model_dump_json(indent=2))


def command_check_profile(args):
    cards = load_cards()
    card = next((c for c in cards if str(c.get("nct_id", "")).lower() == args.nct_id.lower()), None)
    if not card:
        raise SystemExit(f"Trial {args.nct_id} not found in local cards.")
    profile = {"age": args.age, "sex": args.sex}
    for key in GROUP_NAMES:
        value = getattr(args, key)
        profile[key] = None if value == "unspecified" else value == "yes"
    print(json.dumps(check_profile(profile, card), indent=2, ensure_ascii=False))


def command_gap_map(args):
    trials_path = Path(args.data_dir) / "trials.json"
    if not trials_path.exists():
        raise SystemExit("Trial data not found. Run fetch-query first.")
    trials = json.loads(trials_path.read_text(encoding="utf-8"))
    manifest_path = Path(args.data_dir) / "query_manifest.json"
    meta = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    print(json.dumps(build_gap_map(trials, meta.get("query", ""), meta.get("query_type", "condition")),
                     indent=2, ensure_ascii=False))


def command_prepare_golden(args):
    trials_path = Path(args.data_dir) / "trials.json"
    if not trials_path.exists():
        raise SystemExit("Trial data not found. Run fetch-query first.")
    trials = json.loads(trials_path.read_text(encoding="utf-8"))
    print(json.dumps(prepare_golden_template(trials, limit=args.limit,
        second_annotator_fraction=args.second_annotator_fraction, output_path=args.output), indent=2))


def command_evaluate_clinical(args):
    trials_path = Path(args.data_dir) / "trials.json"
    if not trials_path.exists():
        raise SystemExit("Trial data not found. Run fetch-query first.")
    trials = json.loads(trials_path.read_text(encoding="utf-8"))
    print(json.dumps(run_evaluation(args.golden_csv, trials,
        input_usd_per_million=args.input_usd_per_million,
        output_usd_per_million=args.output_usd_per_million,
        report_path=args.report), indent=2, ensure_ascii=False))


def command_check(args):
    cards = load_cards()
    card = next((c for c in cards if c["nct_id"].lower() == args.nct_id.lower()), None)
    if not card:
        raise SystemExit(f"Trial {args.nct_id} not found in local cards. Inspect data/population_cards.json.")
    print(json.dumps(check_claim(card, args.claim), indent=2, ensure_ascii=False))


def command_similarity(args):
    cards = load_cards()
    profile = {"age": args.age, "sex": args.sex, "conditions": args.condition or [],
               "kidney_disease": args.kidney_disease, "liver_disease": args.liver_disease,
               "pregnancy": args.pregnant, "breastfeeding": args.breastfeeding,
               "medications": args.medication or [], "allergies": args.allergy or []}
    print(json.dumps(rank_similar_trials(profile, cards, args.top_k), indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description="Clinical trial population checker MVP")
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("fetch", help="Ask for a target count or fetch that many unique trial records")
    p.add_argument("--count", type=int, default=None, help="Number of unique trial records to download; prompts if omitted")
    p.add_argument("--condition", action="append", help="Condition to search; repeat to add multiple. Defaults to diabetes, hypertension, depression")
    p.set_defaults(func=command_fetch)
    p = sub.add_parser("fetch-query", help="Fetch one condition or drug through every API page")
    p.add_argument("--query", required=True, help="One condition or drug name")
    p.add_argument("--type", required=True, choices=["condition", "drug"],
                   help="Condition uses query.cond; drug uses query.intr")
    p.add_argument("--limit", type=int, default=None, help="Optional maximum number of trials; default fetches all pages")
    p.set_defaults(func=command_fetch_query)
    p = sub.add_parser("fetch-three-conditions", help="Fetch and combine the project's three default conditions")
    p.add_argument("--condition", action="append", help="Condition to fetch; repeat to override the defaults")
    p.add_argument("--limit", type=int, default=None,
                   help="Optional maximum trials per condition; default fetches every page for each")
    p.set_defaults(func=command_fetch_conditions)
    p = sub.add_parser("build-corpus", help="Build RAG chunks and trial-level train/dev/test splits from a downloaded folder")
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.set_defaults(func=command_build_corpus)
    p = sub.add_parser("build-index", help="Build/rebuild persistent ChromaDB index using SentenceTransformers")
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.set_defaults(func=command_build_index)
    p = sub.add_parser("vector-stats", help="Show persistent Chroma vector-index status")
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.set_defaults(func=lambda a: print(json.dumps(vector_stats(Path(a.data_dir) / "chroma_db"), indent=2)))
    p = sub.add_parser("label-data", help="Generate provisional LLM labels from downloaded trials")
    p.add_argument("--data-dir", default=None, help="Folder containing trials.json or population_cards.json; prompts if omitted")
    p.add_argument("--max-trials", type=int, default=None, help="Maximum trials to label; default labels all eligible downloaded trials")
    p.add_argument("--examples-per-trial", type=int, default=4)
    p.add_argument("--model", default=None)
    p.add_argument("--split", choices=["all", "train", "dev", "test"], default="all",
                   help="Which pre-existing trial split to label; use train during development")
    p.add_argument("--resume", action="store_true",
                   help="Resume from outputs/labeling_checkpoint_<split>.json")
    p.set_defaults(func=command_label_data)
    p = sub.add_parser("retrieve-corpus", help="Search RAG chunks across all downloaded trials")
    p.add_argument("--query", required=True, help="Patient profile or eligibility question")
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--top-k", type=int, default=10, help="Maximum distinct trials to retrieve")
    p.add_argument("--chunks-per-trial", type=int, default=2)
    p.set_defaults(func=command_retrieve_corpus)
    p = sub.add_parser("extract-eligibility", help="Extract quote-grounded eligibility fields for one trial")
    p.add_argument("--nct-id", required=True)
    p.add_argument("--no-cache", action="store_true")
    p.set_defaults(func=command_extract_trial)
    p = sub.add_parser("check-profile", help="Check a profile against one trial and refuse when evidence is insufficient")
    p.add_argument("--nct-id", required=True)
    p.add_argument("--age", type=int)
    p.add_argument("--sex", choices=["MALE", "FEMALE", "OTHER", "UNKNOWN"])
    for name in (group.replace("_", "-") for group in GROUP_NAMES):
        p.add_argument("--" + name, dest=name.replace("-", "_"), choices=["yes", "no", "unspecified"], default="unspecified")
    p.set_defaults(func=command_check_profile)
    p = sub.add_parser("gap-map", help="Build measured group-exclusion shares for the fetched query")
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.set_defaults(func=command_gap_map)
    p = sub.add_parser("prepare-clinical-golden", help="Create a manual, double-annotation golden-set template")
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--limit", type=int, choices=range(50, 101), default=50)
    p.add_argument("--second-annotator-fraction", type=float, default=0.2)
    p.add_argument("--output", default=str(Path("outputs") / "clinical_evidence_golden_template.csv"))
    p.set_defaults(func=command_prepare_golden)
    p = sub.add_parser("evaluate-clinical", help="Run the measured golden-set baseline evaluation")
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--golden-csv", default=str(Path("outputs") / "clinical_evidence_golden_template.csv"))
    p.add_argument("--input-usd-per-million", type=float, required=True)
    p.add_argument("--output-usd-per-million", type=float, required=True)
    p.add_argument("--report", default=None)
    p.set_defaults(func=command_evaluate_clinical)
    p = sub.add_parser("compare-conditions",
                       help="Compare group exclusion rates across conditions on equal, recent samples")
    p.add_argument("--per-query", type=int, default=5000, help="Most recent trials to analyse per query")
    p.add_argument("--refresh", action="store_true", help="Re-download instead of reusing data/conditions/")
    p.set_defaults(func=lambda a: print(json.dumps(
        __import__("trial_mvp.condition_compare", fromlist=["x"]).compare_conditions(
            per_query=a.per_query, refresh=a.refresh), indent=2, ensure_ascii=False)))
    p = sub.add_parser("clinical-redteam", help="Run quote-guard hard-case and harmless-lookalike checks")
    p.set_defaults(func=lambda a: print(json.dumps(run_guard_red_team(), indent=2)))
    p = sub.add_parser("check")
    p.add_argument("--nct-id", required=True)
    p.add_argument("--claim", required=True)
    p.set_defaults(func=command_check)
    p = sub.add_parser("similarity")
    p.add_argument("--age", type=int)
    p.add_argument("--sex", choices=["MALE", "FEMALE", "ALL"])
    p.add_argument("--condition", action="append")
    p.add_argument("--kidney-disease", action="store_true")
    p.add_argument("--liver-disease", action="store_true")
    p.add_argument("--pregnant", action="store_true")
    p.add_argument("--breastfeeding", action="store_true")
    p.add_argument("--medication", action="append")
    p.add_argument("--allergy", action="append")
    p.add_argument("--top-k", type=int, default=5)
    p.set_defaults(func=command_similarity)
    p = sub.add_parser("benchmark")
    p.add_argument("--limit", type=int, default=60)
    p.add_argument("--no-llm", action="store_true")
    p.set_defaults(func=lambda a: run_benchmark(load_cards(), a.limit, not a.no_llm))
    p = sub.add_parser("evaluate-hand-labels")
    p.add_argument("--labels-csv", default=None)
    p.set_defaults(func=lambda a: print(json.dumps(evaluate_hand_labels(load_cards(), a.labels_csv), indent=2)))
    p = sub.add_parser("injection-tests")
    p.add_argument("--limit", type=int, default=10)
    p.set_defaults(func=lambda a: print(json.dumps(run_injection_tests(load_cards(), a.limit), indent=2)))
    p = sub.add_parser("grounding-check")
    p.add_argument("--results-csv", default=None)
    p.set_defaults(func=lambda a: print(json.dumps(evaluate_quote_grounding(load_cards(), a.results_csv), indent=2)))
    p = sub.add_parser("cache-stats")
    p.set_defaults(func=lambda a: print(json.dumps(cache_stats(), indent=2)))
    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
