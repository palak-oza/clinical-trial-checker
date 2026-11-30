"""Semantic profile-to-trial ranking using SentenceTransformers embeddings."""
from __future__ import annotations
import math
from .vector_store import embed_texts


def profile_to_text(profile: dict) -> str:
    fields = ["age", "sex", "pregnancy", "breastfeeding", "kidney_disease", "liver_disease",
              "cardiovascular_disease", "cancer", "immunocompromised", "allergy", "smoking",
              "obesity", "cognitive_impairment", "substance_use"]
    parts = []
    for f in fields:
        value = profile.get(f)
        if value not in (None, "", False):
            parts.append(f"{f.replace('_', ' ')} {value}")
    for key in ("conditions", "medications", "allergies"):
        values = profile.get(key, []) or []
        if isinstance(values, str):
            values = [x.strip() for x in values.split(",") if x.strip()]
        parts.extend(str(x) for x in values if str(x).strip())
    return " ".join(parts)


def trial_document(card: dict) -> str:
    return "\n".join([
        f"Trial title: {card.get('title', '')}",
        f"Conditions: {'; '.join(card.get('conditions', []) or [])}",
        f"Interventions: {'; '.join(card.get('interventions', []) or [])}",
        f"Eligibility criteria: {card.get('eligibility_criteria', '') or ''}",
    ])


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a)); nb = math.sqrt(sum(y*y for y in b))
    return dot / (na*nb) if na and nb else 0.0


def rank_similar_trials(profile: dict, cards: list[dict], top_k: int = 5) -> list[dict]:
    """Semantic ranking only; not a medical recommendation or eligibility determination."""
    query = profile_to_text(profile)
    if not query or not cards:
        return []
    docs = [trial_document(c) for c in cards]
    doc_vectors = embed_texts(docs, task_type="RETRIEVAL_DOCUMENT")
    query_vector = embed_texts([query], task_type="RETRIEVAL_QUERY")[0]
    sims = [_cosine(v, query_vector) for v in doc_vectors]
    order = sorted(range(len(sims)), key=lambda i: sims[i], reverse=True)[:max(1, int(top_k))]
    result = []
    for i in order:
        c = cards[i]
        result.append({
            "nct_id": c.get("nct_id"), "title": c.get("title"), "url": c.get("url"),
            "similarity": round(float(sims[i]), 4),
            "note": "Semantic similarity only; not a medical recommendation or eligibility determination.",
        })
    return result
