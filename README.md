# Clinical Evidence Applicability Checker

A research prototype that searches the ClinicalTrials.gov registry, checks eligibility criteria for population claims, and generates a cited evidence summary. It does not determine actual patient eligibility or provide medical advice.

## Claim workflow

The Streamlit app accepts a claim such as `Antibiotic studies include pregnant women.` It retrieves relevant source-linked trial passages using local SentenceTransformers embeddings, runs a quote-validated extractor and guarded applicability checker on each retrieved trial, and then asks Gemini to summarize the checked results. A code result of `not_stated` is a refusal with a reason; Gemini cannot promote it to supported. Its overall verdict is constrained by the checked trial results.

The checker handles seven groups: pregnancy, breastfeeding, kidney impairment, liver impairment, allergy/hypersensitivity, cancer/malignancy, and immunocompromised (including HIV). They are defined once in `trial_mvp/clinical_models.py` (`POPULATION_GROUPS`). Exclusions that cover only part of a group (an allergy to one drug, cancer within a time window, uncontrolled HIV) are `conditional`, so a plain "yes" in a profile is refused with a reason rather than marked excluded. Each extraction status is `excluded`, `included`, `conditional`, or `not_stated`. Deterministic rules handle clear statements. Gemini is used only for ambiguous eligibility sentences. Pydantic rejects non-verbatim quotes. Applicability decisions are cached using registry source and profile traits, never user identity.

## Quick start (Windows)

```powershell
.\run.ps1          # or double-click run.bat
```

`run.ps1` creates `.venv` and installs dependencies the first time, then opens the app at http://localhost:8501. Add `GEMINI_API_KEY` to `.env` for the written summary; without it the code checks and verdicts still work. If no dataset exists yet, fetch one from the app sidebar or with:

```powershell
.\.venv\Scripts\python.exe -m trial_mvp.cli fetch-three-conditions
```

See [commands.md](commands.md) for the full CLI (gap map, hand labels, evaluation). Run the offline tests with `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`.

## Hosting (Streamlit Community Cloud)

The repo ships everything the app needs: trial data, the ChromaDB index with all passage embeddings, a warm extraction cache, and the gap map. The embedding model (~90 MB) downloads from Hugging Face on first start.

1. Push the repo to GitHub (`.gitignore` already excludes `.env` and the 110 MB embedding cache).
2. On https://share.streamlit.io create an app from the repo, main file `app.py`, **Python 3.11** (the pinned CPU-only PyTorch wheel is for 3.11).
3. Paste into **Secrets**:
   ```toml
   GEMINI_API_KEY = "your-key"
   PUBLIC_MODE = "true"
   GEMINI_DAILY_LIMIT = "50"
   ```

If you change the dataset or the extractor, rebuild the gap map locally first so the shipped cache stays warm.

## App

- **Check a claim** - retrieves the most similar trials, runs the quote-validated checker for each named group, and shows a code-derived verdict (Supported / Contradicted / Mixed / Insufficient) with per-trial evidence and a CSV export. Gemini only writes the summary and cannot override the verdict.
- **Check a profile** - searchable trial picker; checks age, sex and the seven population groups against one trial's registry fields.
- **Population gap map** - share of trials that explicitly exclude each group, with a chart and per-trial CSV.

The default fetch combines Type 2 Diabetes, Hypertension, and Depression. Use `python -m trial_mvp.cli fetch-query --type drug --query "amoxicillin"` for a single drug dataset instead. The ClinicalTrials.gov API does not require an API key. The first corpus build downloads the configured SentenceTransformers model and creates a local ChromaDB index.

## Data and evaluation

The API v2 client calls `/api/v2/studies`, uses `query.cond` for conditions and `query.intr` for drugs/interventions, requests up to 100 records per page, and follows `nextPageToken` using `pageToken`. Each record retains NCT ID, eligibility text, minimum age, maximum age, sex, and the source URL. Field mapping is described in the official [API documentation](https://clinicaltrials.gov/data-api/about-api), [study data structure](https://clinicaltrials.gov/data-api/about-api/study-data-structure), and [protocol data element definitions](https://clinicaltrials.gov/policy/protocol-definitions).

`gap-map` reports the measured share of fetched trials whose eligibility text excludes each group, overall and per condition. The evaluation harness samples across the three conditions, generates a 50–100 trial manual-label template, compares the checker with always-supported, keyword search, and plain Gemini baselines, and reports exclusion recall, unsafe support rate, false flags, inter-annotator agreement, measured cost, and p95 latency with raw counts, both combined and per condition. No performance headline is available until data is fetched, labels are completed by two annotators for the marked sample, and the harness runs. See [EVALUATION.md](EVALUATION.md).

Limitations: the registry shows who could enroll, not who did; free-text criteria are noisy and may be incomplete; and a small hand-labeled set shows the design works on those examples, not how it performs on all trials. Exact quote matching confirms text presence, not entailment. This is a research prototype, not a clinical decision support tool.
