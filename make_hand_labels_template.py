from pathlib import Path
import csv, json
from trial_mvp.config import DATA_DIR, OUTPUTS_DIR

cards_path = DATA_DIR / "population_cards.json"
if not cards_path.exists():
    raise SystemExit("Run `python -m trial_mvp.cli fetch` first.")
cards = json.loads(cards_path.read_text(encoding="utf-8"))
fields = ["example_id", "nct_id", "trial_title", "trial_url", "split", "claim", "llm_label", "gold_label", "evidence_quote", "quote_exact_match", "rationale", "review_status", "reviewer_note"]
rows = []
for card in cards:
    rows.append({"example_id": "", "nct_id": card.get("nct_id", ""), "trial_title": card.get("title", ""), "trial_url": card.get("url", ""), "split": "", "claim": "", "llm_label": "", "gold_label": "", "evidence_quote": "", "quote_exact_match": "", "rationale": "", "review_status": "human_annotation_pending", "reviewer_note": ""})
out = OUTPUTS_DIR / "human_gold_review_template.csv"
out.parent.mkdir(exist_ok=True)
with out.open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
print(f"Created {out}. Fill claim and gold_label with reviewed examples before evaluating.")
