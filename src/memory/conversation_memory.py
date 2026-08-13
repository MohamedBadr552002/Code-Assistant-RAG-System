"""
Long-Term Conversation Memory.

Stores:
    - Previous questions
    - Previous generated code
    - User preferences (programming language, framework)
    - Follow-up context

The memory is serialized into a compact string and injected into the LLM
system prompt on every turn so conversations stay context-aware.
"""
import os
import sqlite3
from dataclasses import dataclass
from typing import List, Dict, Optional

from src.config.config import settings


@dataclass
class Turn:
    role: str          # "user" | "assistant"
    content: str
    intent: Optional[str] = None
    code: Optional[str] = None


@dataclass
class UserPreferences:
    language: Optional[str] = None
    framework: Optional[str] = None

    def update_from_text(self, text: str) -> None:
        """Very lightweight preference extraction (keyword based).

        This intentionally stays simple/deterministic — a production system
        could replace this with an LLM extraction call.
        """
        lowered = text.lower()
        languages = ["python", "javascript", "typescript", "java", "c++", "c#", "go", "rust", "sql"]
        frameworks = ["flask", "django", "fastapi", "react", "vue", "angular",
                      "pytorch", "tensorflow", "keras", "streamlit", "express", "next.js"]

        for lang in languages:
            if lang in lowered:
                self.language = lang
        for fw in frameworks:
            if fw in lowered:
                self.framework = fw


class ConversationMemory:
    """SQLite-backed conversation store.

    The public API stays the same so existing code can continue calling the
    same methods without modification.
    """

    def __init__(self, max_turns: int = None, db_path: Optional[str] = None):
        self.max_turns = max_turns or settings.max_history_turns
        self.db_path = db_path or os.path.join(os.getcwd(), "data","conversation","conversation_memory.sqlite3")
        self.history: List[Turn] = []
        self.preferences = UserPreferences()
        self._init_db()
        self._load_state()

    def _init_db(self) -> None:
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    intent TEXT,
                    code TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_preferences (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    language TEXT,
                    framework TEXT
                )
                """
            )
            conn.execute(
                "INSERT OR IGNORE INTO conversation_preferences (id) VALUES (1)"
            )
            conn.commit()

    def _load_state(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                "SELECT role, content, intent, code FROM conversation_turns ORDER BY id ASC"
            ).fetchall()
            self.history = [
                Turn(role=row[0], content=row[1], intent=row[2], code=row[3])
                for row in rows
            ]
            pref_row = conn.execute(
                "SELECT language, framework FROM conversation_preferences WHERE id = 1"
            ).fetchone()
            if pref_row:
                self.preferences = UserPreferences(language=pref_row[0], framework=pref_row[1])

    def _trim(self) -> None:
        # Keep only the most recent N turns to bound context size.
        if len(self.history) > self.max_turns * 2:
            self.history = self.history[-self.max_turns * 2:]
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    "DELETE FROM conversation_turns WHERE id NOT IN (SELECT id FROM conversation_turns ORDER BY id DESC LIMIT ?)",
                    (self.max_turns * 2,),
                )
                conn.commit()

    def _persist_turn(self, role: str, content: str, intent: Optional[str] = None, code: Optional[str] = None) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "INSERT INTO conversation_turns (role, content, intent, code) VALUES (?, ?, ?, ?)",
                (role, content, intent, code),
            )
            conn.commit()

    def _persist_preferences(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE conversation_preferences SET language = ?, framework = ? WHERE id = 1",
                (self.preferences.language, self.preferences.framework),
            )
            conn.commit()

    def add_user_turn(self, content: str, intent: Optional[str] = None) -> None:
        self.preferences.update_from_text(content)
        self._persist_turn(role="user", content=content, intent=intent)
        self._persist_preferences()
        self._load_state()
        self._trim()

    def add_assistant_turn(self, content: str, code: Optional[str] = None) -> None:
        self._persist_turn(role="assistant", content=content, code=code)
        self._load_state()
        self._trim()

    def as_llm_messages(self) -> List[Dict[str, str]]:
        """Return history formatted for the Anthropic messages API."""
        return [{"role": t.role, "content": t.content} for t in self.history]

    def preferences_summary(self) -> str:
        parts = []
        if self.preferences.language:
            parts.append(f"Preferred language: {self.preferences.language}")
        if self.preferences.framework:
            parts.append(f"Preferred framework: {self.preferences.framework}")
        return " | ".join(parts) if parts else "No stated preferences yet."

    def last_assistant_code(self) -> Optional[str]:
        for turn in reversed(self.history):
            if turn.role == "assistant" and turn.code:
                return turn.code
        return None

    def clear(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("DELETE FROM conversation_turns")
            conn.execute("DELETE FROM conversation_preferences")
            conn.execute("INSERT INTO conversation_preferences (id) VALUES (1)")
            conn.commit()
        self.history = []
        self.preferences = UserPreferences()
