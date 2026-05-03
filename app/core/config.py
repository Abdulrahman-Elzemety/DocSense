"""
app/core/config.py
Loads environment variables from the .env file and exposes them as constants.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Always load from the project root .env (two levels up from this file)
_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(_ROOT / ".env", override=False)

# ── OpenAI ──────────────────────────────────────────────────────────────────
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

# ── Storage paths (relative to project root) ────────────────────────────────
VECTOR_STORE_PATH: Path = _ROOT / os.getenv("VECTOR_STORE_PATH", "vector_store")
CHAT_HISTORY_PATH: Path = _ROOT / os.getenv("CHAT_HISTORY_PATH", "chat_history")

# Ensure directories exist
VECTOR_STORE_PATH.mkdir(parents=True, exist_ok=True)
CHAT_HISTORY_PATH.mkdir(parents=True, exist_ok=True)
