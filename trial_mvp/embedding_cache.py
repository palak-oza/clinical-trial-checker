"""Persistent SQLite cache for local SentenceTransformers embeddings."""
from __future__ import annotations
import hashlib
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from .config import DATA_DIR

DB_PATH = DATA_DIR / "embedding_cache.sqlite3"

@contextmanager
def _connect():
    """Open, commit on success, and always close (sqlite3's own context manager never closes)."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""CREATE TABLE IF NOT EXISTS embeddings (
        cache_key TEXT PRIMARY KEY, model TEXT NOT NULL, task_type TEXT NOT NULL,
        dimensions INTEGER NOT NULL, text_hash TEXT NOT NULL, vector_json TEXT NOT NULL,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    conn.commit()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()

def key_for(model: str, task_type: str, dimensions: int, text: str) -> str:
    text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    raw = json.dumps([model, task_type, dimensions, text_hash], separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

def get_many(model: str, task_type: str, dimensions: int, texts: list[str]) -> dict[str, list[float]]:
    keys = {key_for(model, task_type, dimensions, t): t for t in texts}
    if not keys:
        return {}
    found = []
    key_list = list(keys.keys())
    with _connect() as conn:
        # Stay below SQLite's common 999-variable limit for larger corpora.
        for start in range(0, len(key_list), 500):
            part = key_list[start:start + 500]
            found.extend(conn.execute(
                f"SELECT cache_key, vector_json FROM embeddings WHERE cache_key IN ({','.join('?' for _ in part)})",
                part
            ).fetchall())
    out = {}
    for key, vector_json in found:
        try:
            out[keys[key]] = json.loads(vector_json)
        except (json.JSONDecodeError, TypeError):
            continue
    return out

def put_many(model: str, task_type: str, dimensions: int, texts: list[str], vectors: list[list[float]]) -> None:
    if len(texts) != len(vectors):
        raise ValueError("texts and vectors length mismatch")
    rows = []
    for text, vector in zip(texts, vectors):
        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        key = key_for(model, task_type, dimensions, text)
        rows.append((key, model, task_type, dimensions, text_hash,
                     json.dumps(vector, separators=(",", ":"))))
    with _connect() as conn:
        conn.executemany("INSERT OR REPLACE INTO embeddings "
            "(cache_key, model, task_type, dimensions, text_hash, vector_json) VALUES (?, ?, ?, ?, ?, ?)", rows)
        conn.commit()

def embedding_cache_stats() -> dict:
    with _connect() as conn:
        count = conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0]
    return {"embedding_cache_entries": count, "embedding_cache_path": str(DB_PATH)}
