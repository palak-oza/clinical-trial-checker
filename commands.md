# Windows PowerShell commands — Clinical Trial Population Checker

## 0. Just run the app

```powershell
.\run.ps1
```

## 1. Setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

Set `GEMINI_API_KEY=your_actual_key` in `.env` for Gemini text generation and judgments. Embeddings use the local `sentence-transformers/all-MiniLM-L6-v2` model by default; change it with `SENTENCE_TRANSFORMER_MODEL`. ChromaDB is local and persistent. ClinicalTrials.gov API does not require a key. Keep `.env` private. The first embedding build downloads the model and caches vectors in SQLite; it does not call Gemini.

## Primary workflow: Clinical Evidence Applicability Checker

The default project dataset combines all three original conditions: Type 2 Diabetes, Hypertension, and Depression. The fetcher queries each separately, requests `pageSize=100`, follows `nextPageToken` via `pageToken`, deduplicates by NCT ID, and retains which query or queries matched each study. An optional limit applies per condition.

```powershell
# Activate the environment if it is not already active
.\.venv\Scripts\Activate.ps1

# Fetch and combine all three project conditions (all pages)
python -m trial_mvp.cli fetch-three-conditions

# Optional: fetch one intervention/drug dataset instead
# python -m trial_mvp.cli fetch-query --type drug --query "amoxicillin"

# Check the code hard cases and prompt-injection/lookalike inputs
python -m trial_mvp.cli clinical-redteam

# Calculate measured population-group exclusion counts/shares over the fetched trials
python -m trial_mvp.cli gap-map

# Inspect one specific trial's validated extraction and run a profile check
$trialId = (Get-Content data\trials.json -Raw | ConvertFrom-Json | Select-Object -First 1).nct_id
python -m trial_mvp.cli extract-eligibility --nct-id $trialId
python -m trial_mvp.cli check-profile --nct-id $trialId --pregnancy yes

# Create a 50-trial hand-label template (use --limit 51..100 for a larger set)
python -m trial_mvp.cli prepare-clinical-golden --limit 50
```

Open `outputs\clinical_evidence_golden_template.csv`. Independently label `gold_status` and `gold_quote` for all seven groups per trial. Quotes must be exact substrings from `eligibility_criteria`; `not_stated` rows have blank quotes. A second annotator fills `annotator2_status` and `annotator2_quote` only where `annotator2_required` is true. Do not use model-generated labels as gold. Prices below are required inputs: enter the current Gemini input and output USD per million tokens for the selected model; the harness records the supplied values with measured token counts.

```powershell
# Replace these numeric values with current published Gemini rates for your model.
python -m trial_mvp.cli evaluate-clinical --golden-csv outputs\clinical_evidence_golden_template.csv --input-usd-per-million 0.0 --output-usd-per-million 0.0

# Launch the UI. The default claim checks all three conditions for pregnancy evidence.
streamlit run app.py
```

The UI retrieves trial evidence, runs the Pydantic-guarded applicability checker for each retrieved trial and the named population group, and only then calls Gemini to generate the summary from checked statuses and source quotes. The answer verdict is constrained by the code-check results. The gap map reports all-three overall shares and separate condition shares; evaluation samples across conditions and reports both combined and per-condition metrics. `gap-map` and `evaluate-clinical` write their generated artifacts under `outputs\`. No headline performance result exists until the dataset is fetched, a gold set is manually labeled, and the harness completes successfully.

The fetcher's API field mapping follows the official [ClinicalTrials.gov API documentation](https://clinicaltrials.gov/data-api/about-api), [study data structure](https://clinicaltrials.gov/data-api/about-api/study-data-structure), and [protocol element definitions](https://clinicaltrials.gov/policy/protocol-definitions).

## 2. Download a requested number of trial IDs

```powershell
python -m trial_mvp.cli fetch
```

The command asks how many unique trial IDs to download (default 100). Or provide a count directly:

```powershell
python -m trial_mvp.cli fetch --count 100
python -m trial_mvp.cli fetch --count 200 --condition "Type 2 Diabetes" --condition Hypertension --condition Depression
```

Downloads are saved to `data\trials.json`; normalized cards to `data\population_cards.json`. It automatically builds a corpus manifest, source-preserving RAG chunks, train/dev/test splits grouped by trial ID, and a persistent ChromaDB vector index using SentenceTransformers. Actual count can be lower if the API does not return enough unique records.

## 3. Label downloaded records using Gemini

```powershell
python -m trial_mvp.cli label-data
```

The command asks for a downloaded-data folder path (default `data`). It reads `trials.json` or `population_cards.json`, then asks Gemini to generate up to four candidate claims per trial and label each using the trial's criteria. Outputs:

- `outputs\llm_labeled_dataset.csv`
- `outputs\llm_labeled_dataset.jsonl`
- `outputs\train_examples.csv`, `dev_examples.csv`, `test_examples.csv` (and JSONL versions)
- `outputs\human_gold_review_template.csv`
- `outputs\llm_labeling_summary.json`

For an initial low-cost run:

```powershell
python -m trial_mvp.cli label-data --data-dir data --max-trials 10 --examples-per-trial 4
```

For a separate folder:

```powershell
python -m trial_mvp.cli label-data --data-dir "C:\datasets\clinical_trials" --examples-per-trial 4
```

**These are LLM-generated provisional labels, not gold-standard labels.** The pipeline checks whether the evidence quote is an exact substring of the source, but exact matching does not prove the quote logically supports the label. Review labels and quotes against source URLs. Fill `gold_label` in `outputs\human_gold_review_template.csv` only after human review. Allowed labels: `Supported`, `Outside range`, `Explicitly excluded`, `Not stated`.

## 4. Evaluate only human-reviewed labels

```powershell
python -m trial_mvp.cli evaluate-hand-labels --labels-csv outputs\human_gold_review_template.csv
```

The evaluator ignores blank/invalid `gold_label` rows. Do not use `llm_label` as ground truth. Keep the test split held out when tuning prompts or retrieval.

## 5. Rebuild corpus from an existing downloaded folder

```powershell
python -m trial_mvp.cli build-corpus --data-dir "C:\datasets\clinical_trials"
```

## 6. Existing RAG/checker commands

```powershell
python -m trial_mvp.cli check --nct-id NCT01234567 --claim "The trial population includes pregnant women."
python -m trial_mvp.cli benchmark --limit 60
python -m trial_mvp.cli benchmark --limit 60 --no-llm
python -m trial_mvp.cli grounding-check
python -m trial_mvp.cli injection-tests --limit 10
python -m trial_mvp.cli cache-stats
streamlit run app.py
```

## Data split and limitations

- Splits are by trial ID, reducing same-trial leakage across train/dev/test; they are not patient-level clinical validation.
- RAG chunks retain original source text and ClinicalTrials.gov URLs. Corpus-wide retrieval uses local SentenceTransformers embeddings and persistent ChromaDB. Gemini is used for judgments and label generation.
- LLM labels are noisy synthetic annotations; human review is required before accuracy reporting.
- The prototype is educational and does not determine actual patient eligibility or replace clinician/trial-site screening.


## Corpus-wide RAG retrieval

```powershell
# Build chunks after fetching data (fetch does this automatically; rerun if data was copied in manually)
python -m trial_mvp.cli build-corpus --data-dir data

# Build/rebuild persistent vector index from saved chunks (downloads the model on first use)
python -m trial_mvp.cli build-index --data-dir data
python -m trial_mvp.cli vector-stats

# Search semantically across all chunks and return passages from top distinct trials
python -m trial_mvp.cli retrieve-corpus --query "age 55 female type 2 diabetes kidney disease" --top-k 10 --chunks-per-trial 2

# Launch the UI to enter a claim and get a corpus-wide Gemini answer
streamlit run app.py
```

In the app, enter a claim such as `Antibiotic studies include pregnant women.` and click **Retrieve evidence and generate answer**. The app searches the corpus, displays the source passages, then asks Gemini to summarize the evidence by trial. For a dataset created before claim-topic metadata was added, rerun `build-corpus` and `build-index` before launching the app.

```powershell
python -m unittest discover -s tests -v
```


## Windows one-time setup

Run `setup.bat` or `.\setup.ps1` from the extracted project folder. Then edit `.env` and add `GEMINI_API_KEY`.

Embedding cache: `data\embedding_cache.sqlite3`; response cache: `data\llm_cache.sqlite3`; vector index: `data\chroma_db\`. `python -m trial_mvp.cli cache-stats` and `python -m trial_mvp.cli vector-stats` show cache/index status.
