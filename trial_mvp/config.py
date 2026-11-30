from pathlib import Path
import os
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
OUTPUTS_DIR = ROOT / "outputs"
DATA_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)


def _streamlit_secret(name: str) -> str | None:
    """Read a top-level Streamlit secret when running under `streamlit run` (hosted deploys)."""
    try:
        from streamlit import runtime
        if not runtime.exists():
            return None
        import streamlit as st
        value = st.secrets.get(name)
    except Exception:  # no secrets file, or Streamlit not running
        return None
    return None if value is None else str(value)


def setting(name: str, default: str = "") -> str:
    """Environment variable (or .env) first, then Streamlit secrets, then the default."""
    value = os.getenv(name)
    if value is None:
        value = _streamlit_secret(name)
    return (default if value is None else value).strip()


CTG_API = "https://clinicaltrials.gov/api/v2/studies"
GEMINI_API_KEY = setting("GEMINI_API_KEY")
GEMINI_MODEL = setting("GEMINI_MODEL", "gemini-3.5-flash")
SENTENCE_TRANSFORMER_MODEL = setting("SENTENCE_TRANSFORMER_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
_chroma_env = Path(setting("CHROMA_DIR", str(DATA_DIR / "chroma_db"))).expanduser()
# Relative paths in .env resolve against the project root, not the shell's current folder.
CHROMA_DIR = _chroma_env if _chroma_env.is_absolute() else (ROOT / _chroma_env)
DEFAULT_CONDITIONS = ["Type 2 Diabetes", "Hypertension", "Depression"]


def portable_path(path) -> str:
    """Path relative to the project root when inside it, so saved manifests don't leak local folders."""
    resolved = Path(path).expanduser().resolve()
    try:
        return resolved.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(resolved)


# Public deployments: hide actions that overwrite data or make bulk Gemini calls.
PUBLIC_MODE = setting("PUBLIC_MODE").lower() in {"1", "true", "yes", "on"}
# Max Gemini summaries per day across all visitors (0 = unlimited). Defaults to 50 in public mode.
try:
    GEMINI_DAILY_LIMIT = max(0, int(setting("GEMINI_DAILY_LIMIT", "50" if PUBLIC_MODE else "0")))
except ValueError:
    GEMINI_DAILY_LIMIT = 50 if PUBLIC_MODE else 0
LABELS = ["Supported", "Outside range", "Explicitly excluded", "Not stated"]
CONDITIONS = {
    "type 2 diabetes": "Type 2 Diabetes",
    "hypertension": "Hypertension",
    "depression": "Depression",
}
