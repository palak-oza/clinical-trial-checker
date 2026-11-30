"""Local RAG over original ClinicalTrials.gov eligibility text with quote-level citations."""
from __future__ import annotations
import json
from pathlib import Path
import math
from .vector_store import embed_texts, query_vector_index


def chunk_criteria(text: str, max_chars: int = 900, overlap: int = 120) -> list[str]:
    """Create overlapping slices of the original text without rewriting characters."""
    text = text or ""
    if not text.strip():
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + max_chars)
        # Prefer a nearby newline boundary but preserve exact source substring.
        if end < len(text):
            boundary = text.rfind("\n", start + max_chars // 2, end)
            if boundary > start:
                end = boundary
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def retrieve_evidence(card: dict, query: str, top_k: int = 4) -> list[dict]:
    """Semantic retrieval over one trial's criteria using SentenceTransformers."""
    criteria = card.get("eligibility_criteria", "") or ""
    chunks = chunk_criteria(criteria)
    if not chunks or not query.strip():
        return []
    document_vectors = embed_texts(chunks, task_type="RETRIEVAL_DOCUMENT")
    query_vector = embed_texts([query], task_type="RETRIEVAL_QUERY")[0]
    scores = [_cosine(v, query_vector) for v in document_vectors]
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    result = []
    for idx in order:
        score = float(scores[idx])
        quote = chunks[idx]
        result.append({
            "source": "ClinicalTrials.gov eligibility criteria",
            "quote": quote,
            "citation": {"title": card.get("title", ""), "nct_id": card.get("nct_id", ""),
                         "url": card.get("url", ""),
                         "field": "protocolSection.eligibilityModule.eligibilityCriteria"},
            "retrieval_score": round(score, 4),
            "grounded": bool(quote and quote in criteria),
            "retrieval_method": "SentenceTransformers embeddings",
        })
        if len(result) >= top_k:
            break
    return result


def verify_quotes_against_source(card: dict, quotes: list[str]) -> dict:
    """Exact substring grounding check against original criteria text."""
    source = card.get("eligibility_criteria", "") or ""
    checked = [{"quote": q, "exact_match": bool(q and q in source)} for q in quotes]
    n = len(checked)
    return {"checked": n, "exact_matches": sum(x["exact_match"] for x in checked),
            "grounding_rate": (sum(x["exact_match"] for x in checked) / n if n else None),
            "details": checked}



def load_corpus_chunks(data_dir: str | Path) -> list[dict]:
    """Load source-linked chunks created by `build-corpus` from the entire local corpus."""
    data_dir = Path(data_dir).expanduser().resolve()
    path = data_dir / "rag_chunks.jsonl"
    if not path.exists():
        raise FileNotFoundError(
            f"RAG corpus not found at {path}. Run `python -m trial_mvp.cli build-corpus --data-dir \"{data_dir}\"` first."
        )
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("nct_id") and str(row.get("text", "")).strip():
                rows.append(row)
    if not rows:
        raise ValueError(f"No searchable eligibility chunks found in {path}. Fetch trials with eligibility criteria first.")
    return rows


def retrieve_corpus_evidence(query: str, data_dir: str | Path, top_k: int = 10,
                             chunks_per_trial: int = 2) -> list[dict]:
    """Search the persistent Chroma index built from all corpus chunks with SentenceTransformers."""
    data_dir = Path(data_dir).expanduser().resolve()
    chunks_path = data_dir / "rag_chunks.jsonl"
    if not chunks_path.exists():
        raise FileNotFoundError(
            f"RAG corpus not found at {chunks_path}. Run `python -m trial_mvp.cli build-corpus --data-dir \"{data_dir}\"` first."
        )
    return query_vector_index(query, top_k=top_k, chunks_per_trial=chunks_per_trial,
                              chroma_path=data_dir / "chroma_db")


def profile_to_retrieval_query(profile: dict) -> str:
    """Turn a structured profile into a transparent semantic retrieval query."""
    parts = []
    for key in ("age", "sex"):
        value = profile.get(key)
        if value not in (None, "", False):
            parts.append(f"{key.replace('_', ' ')} {value}")
    aliases = {
        "kidney_disease": "kidney disease chronic kidney disease renal impairment",
        "liver_disease": "liver disease hepatic impairment",
        "pregnancy": "pregnant pregnancy",
        "breastfeeding": "breastfeeding lactating",
        "cardiovascular_disease": "cardiovascular disease heart failure",
        "cancer": "cancer malignancy",
        "immunocompromised": "immunocompromised immunosuppressed HIV",
        "smoking": "smoking tobacco",
        "obesity": "obesity BMI",
        "cognitive_impairment": "cognitive impairment dementia Alzheimer's",
        "substance_use": "substance use disorder substance abuse",
    }
    for key, phrase in aliases.items():
        if profile.get(key):
            parts.append(phrase)
    for key in ("conditions", "medications", "allergies"):
        values = profile.get(key, []) or []
        if isinstance(values, str):
            values = [v.strip() for v in values.split(",") if v.strip()]
        parts.extend(str(v) for v in values if str(v).strip())
    return " ".join(parts)
