# Project files

## Application code

- `app.py`: Streamlit user interface.
- `trial_mvp/clinicaltrials_api.py`: fetches and normalizes ClinicalTrials.gov API v2 records.
- `trial_mvp/population_cards.py`: builds structured trial population cards and keyword evidence candidates.
- `trial_mvp/dataset_pipeline.py`: builds source-preserving chunks and trial-level splits; uses Gemini for provisional labels.
- `trial_mvp/retrieval.py`: chunks source text, retrieves passages, and checks exact-quote grounding.
- `trial_mvp/vector_store.py`: SentenceTransformers embeddings and persistent ChromaDB index/search.
- `trial_mvp/embedding_cache.py`: SQLite cache for local embedding vectors.
- `trial_mvp/gemini_baseline.py`: Gemini judgments and retrieved-trial assessments with citations and response caching.
- `trial_mvp/cache.py`: SQLite cache statistics for Gemini responses and embeddings.
- `trial_mvp/checker.py`: rule-based eligibility-claim baseline.
- `trial_mvp/similarity.py`: semantic profile-to-trial ranking.
- `trial_mvp/benchmark.py`: rule/Gemini comparison benchmark.
- `trial_mvp/evaluation.py`: human-label, quote-grounding, and prompt-injection evaluation.
- `trial_mvp/cli.py`: command-line entry points for fetch, indexing, retrieval, labeling, and evaluation.
- `trial_mvp/clinical_models.py`: Pydantic evidence, profile, age range, and guarded decision records.
- `trial_mvp/eligibility_extractor.py`: deterministic extraction with Gemini only for ambiguous criteria and exact-quote validation.
- `trial_mvp/clinical_checker.py`: trait-only cache and guarded applicability decisions; also gates claim answers.
- `trial_mvp/gap_map.py`: measured excluded/included/conditional/not-stated counts per population group.
- `trial_mvp/evaluation_harness.py`: manual gold-set template, dual annotation agreement, baseline metrics, latency/cost, and red-team cases.
- `trial_mvp/config.py`: environment and path configuration.

## Setup and documentation

- `requirements.txt`: Python dependencies.
- `.env.example`: Gemini key and optional local embedding/vector-store settings.
- `run.ps1`, `run.bat`: start the app (runs setup first if `.venv` is missing).
- `setup.bat`, `setup.ps1`: Windows environment setup.
- `tests/`: offline unit tests (`python -m unittest discover -s tests -v`).
- `README.md`: project overview and workflows.
- `commands.md`: copy-paste PowerShell commands.
- `EVALUATION.md`: evaluation protocol.

## Generated files

- `data/trials.json`, `data/population_cards.json`: downloaded and normalized trial records.
- `data/rag_chunks.jsonl`: source-linked eligibility chunks.
- `data/splits/`: train/dev/test records grouped by trial ID.
- `data/chroma_db/`: persistent ChromaDB vector index.
- `data/embedding_cache.sqlite3`, `data/llm_cache.sqlite3`: embedding and Gemini response caches.
- `outputs/`: provisional LLM annotations, human review templates, and evaluation results.
- `outputs/clinical_evidence_golden_template.csv`: 50–100 trial manual gold-set template with registry age/sex values prefilled.
- `outputs/clinical_evidence_evaluation_report.json`: harness-generated report after human labels and second annotations are complete.
