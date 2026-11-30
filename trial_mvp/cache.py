"""SQLite cache for Gemini judgments; cache key includes model, NCT ID, claim, and criteria hash."""
from __future__ import annotations
import hashlib
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from .config import DATA_DIR

DB_PATH = DATA_DIR / "llm_cache.sqlite3"


@contextmanager
def _connect():
    """Open, commit on success, and always close (sqlite3's own context manager never closes)."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.execute("""CREATE TABLE IF NOT EXISTS gemini_cache (
        cache_key TEXT PRIMARY KEY,
        model TEXT NOT NULL,
        nct_id TEXT,
        claim TEXT NOT NULL,
        response_json TEXT NOT NULL,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP
    )""")
    conn.commit()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def make_cache_key(model: str, card: dict, claim: str) -> str:
    criteria_hash = hashlib.sha256((card.get("eligibility_criteria") or "").encode("utf-8")).hexdigest()
    raw = json.dumps({"model": model, "nct_id": card.get("nct_id"), "claim": claim,
                      "criteria_hash": criteria_hash}, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def get_cached(model: str, card: dict, claim: str):
    key = make_cache_key(model, card, claim)
    with _connect() as conn:
        row = conn.execute("SELECT response_json FROM gemini_cache WHERE cache_key=?", (key,)).fetchone()
    if not row:
        return None
    try:
        result = json.loads(row[0])
        result["cache_hit"] = True
        return result
    except json.JSONDecodeError:
        return None


def put_cached(model: str, card: dict, claim: str, response: dict):
    key = make_cache_key(model, card, claim)
    payload = dict(response)
    payload.pop("cache_hit", None)
    with _connect() as conn:
        conn.execute("INSERT OR REPLACE INTO gemini_cache(cache_key, model, nct_id, claim, response_json) VALUES (?, ?, ?, ?, ?)",
                     (key, model, card.get("nct_id"), claim, json.dumps(payload, ensure_ascii=False)))
        conn.commit()


def cache_stats():
    with _connect() as conn:
        total = conn.execute("SELECT COUNT(*) FROM gemini_cache").fetchone()[0]
    from .embedding_cache import embedding_cache_stats
    return {"gemini_response_cache_entries": total, "gemini_response_cache_path": str(DB_PATH),
            **embedding_cache_stats()}
