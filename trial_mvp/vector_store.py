"""Persistent Chroma vector store using local SentenceTransformer embeddings."""
from __future__ import annotations
import json
from functools import lru_cache
from pathlib import Path
from .config import SENTENCE_TRANSFORMER_MODEL, CHROMA_DIR, portable_path
from .embedding_cache import get_many, put_many

COLLECTION_NAME = "clinical_trial_eligibility_chunks"
BATCH_SIZE = 32

@lru_cache(maxsize=2)
def _model():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("SentenceTransformers is not installed. Run: pip install -r requirements.txt") from exc
    return SentenceTransformer(SENTENCE_TRANSFORMER_MODEL)


def _dimensions() -> int:
    model = _model()
    # sentence-transformers renamed this method; support both old and new releases.
    getter = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    return int(getter())

def embed_texts(texts: list[str], task_type: str = "") -> list[list[float]]:
    """Embed texts locally with SentenceTransformers and cache the vectors in SQLite.

    ``task_type`` is retained for call-site compatibility; SentenceTransformers uses
    the same encoder for queries and documents.
    """
    if not texts:
        return []
    clean = [str(t or "") for t in texts]
    model = _model()
    dimensions = _dimensions()
    cache_task = "sentence-transformers"
    cached = get_many(SENTENCE_TRANSFORMER_MODEL, cache_task, dimensions, clean)
    missing_unique = list(dict.fromkeys(t for t in clean if t not in cached))
    for start in range(0, len(missing_unique), BATCH_SIZE):
        batch = missing_unique[start:start+BATCH_SIZE]
        encoded = model.encode(batch, batch_size=BATCH_SIZE, convert_to_numpy=True,
                               normalize_embeddings=True, show_progress_bar=False)
        vectors = [[float(v) for v in vector] for vector in encoded]
        if len(vectors) != len(batch) or any(len(vector) != dimensions for vector in vectors):
            raise RuntimeError("SentenceTransformers returned embeddings with an unexpected shape.")
        put_many(SENTENCE_TRANSFORMER_MODEL, cache_task, dimensions, batch, vectors)
        cached.update(dict(zip(batch, vectors)))
    return [cached[t] for t in clean]

def _chroma_client(path: str | Path | None = None):
    try:
        import chromadb
    except ImportError as exc:
        raise RuntimeError("ChromaDB is not installed. Run: pip install -r requirements.txt") from exc
    persist_path = Path(path or CHROMA_DIR).expanduser().resolve()
    persist_path.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(persist_path))

def build_vector_index(chunks_path: str | Path, chroma_path: str | Path | None = None,
                       rebuild: bool = True) -> dict:
    chunks_path = Path(chunks_path).expanduser().resolve()
    if not chunks_path.exists():
        raise FileNotFoundError(f"RAG chunks not found: {chunks_path}")
    rows = []
    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("chunk_id") and row.get("nct_id") and str(row.get("text", "")).strip():
                rows.append(row)
    if not rows:
        raise ValueError(f"No valid chunks found in {chunks_path}")
    client = _chroma_client(chroma_path)
    try:
        if rebuild:
            try:
                client.delete_collection(COLLECTION_NAME)
            except Exception:
                pass
        collection = client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine", "embedding_model": SENTENCE_TRANSFORMER_MODEL,
                      "embedding_dimensions": _dimensions()},
        )
        # A fresh collection is rebuilt on corpus changes, so no stale chunks remain.
        # Add study metadata to the vector input so topic queries (for example,
        # antibiotic studies) can find criteria chunks that do not repeat that topic.
        # Keep the stored document itself as the exact eligibility source passage.
        texts = ["\n".join([
            f"Trial title: {row.get('trial_title', '')}",
            f"Conditions: {', '.join(row.get('conditions', []) or []) if isinstance(row.get('conditions', []), list) else row.get('conditions', '')}",
            f"Interventions: {', '.join(row.get('interventions', []) or []) if isinstance(row.get('interventions', []), list) else row.get('interventions', '')}",
            f"Eligibility criteria passage: {row['text']}",
        ]) for row in rows]
        vectors = embed_texts(texts, task_type="RETRIEVAL_DOCUMENT")
        batch_size = 200
        for start in range(0, len(rows), batch_size):
            part_rows = rows[start:start+batch_size]
            part_vectors = vectors[start:start+batch_size]
            ids, docs, metas = [], [], []
            for row in part_rows:
                ids.append(str(row["chunk_id"]))
                docs.append(str(row["text"]))
                # Chroma metadata values must be scalar and non-null.
                metas.append({
                    "nct_id": str(row.get("nct_id", "")),
                    "trial_title": str(row.get("trial_title", "") or ""),
                    "trial_url": str(row.get("trial_url", "") or ""),
                    "conditions": ", ".join(row.get("conditions", []) or []) if isinstance(row.get("conditions", []), list) else str(row.get("conditions", "") or ""),
                    "interventions": ", ".join(row.get("interventions", []) or []) if isinstance(row.get("interventions", []), list) else str(row.get("interventions", "") or ""),
                    "source_field": str(row.get("source_field", "eligibility_criteria") or "eligibility_criteria"),
                    "chunk_index": int(row.get("chunk_index", 0) or 0),
                    "split": str(row.get("split", "train") or "train"),
                })
            collection.upsert(ids=ids, embeddings=part_vectors, documents=docs, metadatas=metas)
        return {"vector_index_built": True, "collection": COLLECTION_NAME,
                "chunk_count": collection.count(), "chroma_path": portable_path(chroma_path or CHROMA_DIR),
                "embedding_model": SENTENCE_TRANSFORMER_MODEL,
                "embedding_dimensions": _dimensions(),
                "embedding_cache_used": True}
    finally:
        # PersistentClient doesn't need explicit close in current Chroma API.
        pass

def query_vector_index(query: str, top_k: int = 10, chunks_per_trial: int = 2,
                       chroma_path: str | Path | None = None) -> list[dict]:
    query = (query or "").strip()
    if not query:
        return []
    client = _chroma_client(chroma_path)
    try:
        collection = client.get_collection(COLLECTION_NAME)
    except Exception as exc:
        raise FileNotFoundError("Persistent Chroma index not found. Run `python -m trial_mvp.cli build-index --data-dir data` first.") from exc
    count = collection.count()
    if count == 0:
        return []
    query_vector = embed_texts([query], task_type="RETRIEVAL_QUERY")[0]
    requested = min(count, max(int(top_k) * max(1, int(chunks_per_trial)) * 8, int(top_k) * 5))
    found = collection.query(query_embeddings=[query_vector], n_results=requested,
                             include=["documents", "metadatas", "distances"])
    docs = (found.get("documents") or [[]])[0]
    metas = (found.get("metadatas") or [[]])[0]
    distances = (found.get("distances") or [[]])[0]
    by_trial: dict[str, list[dict]] = {}
    for doc, meta, distance in zip(docs, metas, distances):
        meta = meta or {}
        nct_id = str(meta.get("nct_id", ""))
        if not nct_id:
            continue
        score = 1.0 - float(distance) if distance is not None else 0.0
        item = {
            "chunk_id": f"{nct_id}-C{meta.get('chunk_index', '')}",
            "source": "ClinicalTrials.gov eligibility criteria",
            "quote": str(doc or ""),
            "citation": {"title": str(meta.get("trial_title", "")), "nct_id": nct_id,
                         "url": str(meta.get("trial_url", f"https://clinicaltrials.gov/study/{nct_id}")),
                         "field": str(meta.get("source_field", "eligibility_criteria"))},
            "study_context": {"conditions": str(meta.get("conditions", "")),
                              "interventions": str(meta.get("interventions", ""))},
            "retrieval_score": round(score, 4),
            "grounded": bool(doc),
            "split": str(meta.get("split", "")),
            "retrieval_method": "SentenceTransformers cosine similarity via persistent ChromaDB",
        }
        by_trial.setdefault(nct_id, []).append(item)
    ranked = sorted(by_trial.items(), key=lambda kv: max(x["retrieval_score"] for x in kv[1]), reverse=True)
    output = []
    for _, items in ranked[:max(1, int(top_k))]:
        items.sort(key=lambda x: x["retrieval_score"], reverse=True)
        output.extend(items[:max(1, int(chunks_per_trial))])
    return output

def vector_stats(chroma_path: str | Path | None = None) -> dict:
    path = Path(chroma_path or CHROMA_DIR).expanduser().resolve()
    result = {"chroma_path": str(path), "collection": COLLECTION_NAME,
              "embedding_model": SENTENCE_TRANSFORMER_MODEL,
              "exists": path.exists(), "chunk_count": 0}
    if not path.exists():
        return result
    try:
        client = _chroma_client(path)
        collection = client.get_collection(COLLECTION_NAME)
        result["chunk_count"] = collection.count()
        result["embedding_dimensions"] = int((collection.metadata or {}).get("embedding_dimensions", 0)) or None
        result["exists"] = True
    except Exception:
        result["exists"] = False
    return result
