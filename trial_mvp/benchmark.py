"""Generate synthetic claims and evaluate rule checker against a Gemini baseline."""
from __future__ import annotations
import json
import time
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from .config import DATA_DIR, OUTPUTS_DIR, LABELS
from .checker import check_claim
from .gemini_baseline import judge_with_gemini


def generate_claims(cards: list[dict], per_trial: int = 5) -> list[dict]:
    claims = []
    for card in cards:
        nct = card.get("nct_id")
        title = card.get("title")
        lo = card.get("min_age_years")
        hi = card.get("max_age_years")
        age = int(lo) if lo is not None else 18
        if age < 0:
            age = 18
        if hi is not None and hi < age:
            age = int(hi)
        candidate = [
            (f"The trial population includes adults aged {max(18, age)} years.", "template_age_in_range"),
            (f"The trial population includes adults over {int(hi + 10) if hi is not None else 90} years.", "template_age_over_max"),
            ("The trial population includes pregnant women.", "template_pregnancy"),
            ("The trial population includes men.", "template_men"),
            ("The trial population includes people with chronic kidney disease.", "template_kidney"),
            ("The trial population includes breastfeeding women.", "template_breastfeeding"),
        ]
        for claim, template in candidate[:max(per_trial, 1)]:
            claims.append({"nct_id": nct, "title": title, "claim": claim, "template": template})
    return claims


def _cards_by_id(cards):
    return {c.get("nct_id"): c for c in cards}


def run_benchmark(cards: list[dict], limit: int = 60, run_llm: bool = True) -> dict:
    claims = generate_claims(cards)
    if limit > 0:
        claims = claims[:limit]
    lookup = _cards_by_id(cards)
    rows = []
    for idx, item in enumerate(claims, 1):
        card = lookup.get(item["nct_id"])
        if not card:
            continue
        rule = check_claim(card, item["claim"])
        row = {**item, "rule_label": rule["label"], "rule_reason_codes": "|".join(rule["reason_codes"]),
               "rule_evidence": " | ".join(e.get("quote", "") for e in rule["evidence"])}
        if run_llm:
            try:
                llm = judge_with_gemini(card, item["claim"])
                row.update({"gemini_label": llm["label"], "gemini_reason": llm.get("reason", ""),
                            "gemini_evidence": llm.get("evidence_quote", ""),
                            "gemini_seconds": llm.get("elapsed_seconds"),
                            "gemini_prompt_tokens": llm.get("prompt_tokens"),
                            "gemini_output_tokens": llm.get("output_tokens")})
            except Exception as exc:
                row.update({"gemini_label": "ERROR", "gemini_reason": str(exc), "gemini_evidence": ""})
        rows.append(row)
        if idx % 10 == 0:
            print(f"Processed {idx}/{len(claims)} claims")
    df = pd.DataFrame(rows)
    csv_path = OUTPUTS_DIR / "benchmark_results.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    metrics = {"n_claims": len(df), "labels": LABELS, "results_csv": str(csv_path)}
    # Synthetic templates do not have trustworthy gold labels; agreement is not accuracy.
    if run_llm and "gemini_label" in df:
        valid = df[df["gemini_label"].isin(LABELS)]
        if len(valid):
            metrics["rule_vs_gemini_agreement"] = round(float((valid["rule_label"] == valid["gemini_label"]).mean()), 4)
            metrics["warning"] = "This is agreement with an LLM baseline, not accuracy. Hand-label a separate sample for valid accuracy."
    metrics_path = OUTPUTS_DIR / "benchmark_summary.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    return metrics


def evaluate_hand_labels(cards: list[dict], labels_csv: str | None = None) -> dict:
    """Evaluate rule checker against hand labels in outputs/hand_labels_template.csv."""
    path = labels_csv or str(OUTPUTS_DIR / "hand_labels_template.csv")
    df = pd.read_csv(path)
    required = {"nct_id", "claim", "gold_label"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {sorted(required)}")
    lookup = _cards_by_id(cards)
    pred, gold = [], []
    rows = []
    for _, r in df.iterrows():
        card = lookup.get(str(r["nct_id"]))
        if not card:
            continue
        result = check_claim(card, str(r["claim"]))
        pred.append(result["label"])
        gold.append(str(r["gold_label"]))
        rows.append({**r.to_dict(), "predicted_label": result["label"],
                     "reason_codes": "|".join(result["reason_codes"]),
                     "evidence": " | ".join(x.get("quote", "") for x in result["evidence"])})
    if not rows:
        raise ValueError("No hand-labelled rows matched downloaded trial IDs.")
    out = pd.DataFrame(rows)
    out.to_csv(OUTPUTS_DIR / "hand_label_predictions.csv", index=False, encoding="utf-8-sig")
    report = classification_report(gold, pred, labels=LABELS, output_dict=True, zero_division=0)
    cm = confusion_matrix(gold, pred, labels=LABELS).tolist()
    result = {"accuracy": float(accuracy_score(gold, pred)), "classification_report": report,
              "confusion_matrix_labels": LABELS, "confusion_matrix": cm, "n": len(rows)}
    (OUTPUTS_DIR / "hand_label_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
