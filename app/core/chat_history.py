"""
app/core/chat_history.py
Persists and loads multi-turn chat history to/from a JSON file on disk.
Each conversation session is keyed by a session ID.
"""
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any

from app.core.config import CHAT_HISTORY_PATH

_HISTORY_FILE = CHAT_HISTORY_PATH / "history.json"


def _load_all() -> Dict[str, Any]:
    if _HISTORY_FILE.exists():
        with open(_HISTORY_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _save_all(data: Dict[str, Any]) -> None:
    with open(_HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_session(session_id: str) -> List[Dict[str, str]]:
    """Return the list of messages for a session (empty list if new)."""
    all_data = _load_all()
    return all_data.get(session_id, {}).get("messages", [])


def save_session(session_id: str, messages: List[Dict[str, str]]) -> None:
    """Persist all messages for a session."""
    all_data = _load_all()
    if session_id not in all_data:
        all_data[session_id] = {
            "created_at": datetime.now().isoformat(),
            "messages": [],
        }
    all_data[session_id]["messages"] = messages
    all_data[session_id]["updated_at"] = datetime.now().isoformat()
    _save_all(all_data)


def list_sessions() -> List[Dict[str, Any]]:
    """Return summary info for all saved sessions."""
    all_data = _load_all()
    sessions = []
    for sid, val in all_data.items():
        msgs = val.get("messages", [])
        first_q = next((m["content"] for m in msgs if m["role"] == "user"), "")
        sessions.append(
            {
                "id": sid,
                "created_at": val.get("created_at", ""),
                "updated_at": val.get("updated_at", ""),
                "message_count": len(msgs),
                "preview": first_q[:80],
            }
        )
    return sorted(sessions, key=lambda s: s["updated_at"], reverse=True)


def delete_session(session_id: str) -> bool:
    """Delete a session. Returns True if it existed."""
    all_data = _load_all()
    if session_id in all_data:
        del all_data[session_id]
        _save_all(all_data)
        return True
    return False


def clear_all_sessions() -> int:
    """Delete all sessions. Returns the count deleted."""
    all_data = _load_all()
    count = len(all_data)
    _save_all({})
    return count
