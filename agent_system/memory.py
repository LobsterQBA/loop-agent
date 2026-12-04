"""SQLite-backed memory and run history.

The database is intentionally small enough to inspect with the sqlite3 CLI.
Each method opens a short-lived connection so the threaded local server can use
the store without sharing connection state between requests.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY,
    key TEXT NOT NULL UNIQUE,
    value TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY,
    user_message TEXT NOT NULL,
    reply TEXT NOT NULL,
    mode TEXT NOT NULL,
    model TEXT NOT NULL DEFAULT 'unknown',
    iterations INTEGER NOT NULL,
    trace_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'completed',
    error TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

TURN_COLUMNS = {
    "model": "TEXT NOT NULL DEFAULT 'unknown'",
    "status": "TEXT NOT NULL DEFAULT 'completed'",
    "error": "TEXT",
}


def _literal_like_pattern(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _read_turn_row(row: sqlite3.Row) -> dict:
    turn = dict(row)
    # SQLite can return BLOBs from TEXT columns. Treat unreadable outcomes as missing.
    if not isinstance(turn["reply"], str):
        turn["reply"] = ""
    if not isinstance(turn["error"], str):
        turn["error"] = None
    return turn


class CorruptTraceError(ValueError):
    """A saved turn does not contain a readable list of trace events."""


class MemoryStore:
    """Durable local facts plus an inspectable ledger of agent turns."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(turns)")}
            for name, definition in TURN_COLUMNS.items():
                if name not in columns:
                    conn.execute(f"ALTER TABLE turns ADD COLUMN {name} {definition}")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # SQLite's transaction context commits/rolls back but does not close.
        with closing(sqlite3.connect(self.path, timeout=3)) as conn:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA busy_timeout=3000")
            with conn:
                yield conn

    def remember(self, key: str, value: str) -> dict:
        key = " ".join(key.strip().split())[:80]
        value = " ".join(value.strip().split())[:500]
        if not key or not value:
            raise ValueError("key and value must not be empty")
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO memories (key, value) VALUES (?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value=excluded.value,
                    updated_at=datetime('now')""",
                (key, value),
            )
            conn.commit()
        return {"saved": True, "key": key, "value": value}

    def recall(self, query: str = "", limit: int = 8) -> list[dict]:
        limit = max(1, min(int(limit), 20))
        query = " ".join(query.strip().split())[:80]
        with self._connect() as conn:
            if query:
                needle = _literal_like_pattern(query)
                rows = conn.execute(
                    """SELECT key, value, updated_at FROM memories
                    WHERE key LIKE ? ESCAPE '\\' OR value LIKE ? ESCAPE '\\'
                    ORDER BY updated_at DESC, id DESC LIMIT ?""",
                    (needle, needle, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """SELECT key, value, updated_at FROM memories
                    ORDER BY updated_at DESC, id DESC LIMIT ?""",
                    (limit,),
                ).fetchall()
        return [dict(row) for row in rows]

    def record_turn(
        self,
        *,
        user_message: str,
        reply: str,
        mode: str,
        model: str,
        iterations: int,
        trace: list[dict],
        status: str = "completed",
        error: str | None = None,
    ) -> int:
        if status not in {"completed", "incomplete", "failed"}:
            raise ValueError("status must be completed, incomplete, or failed")
        with self._connect() as conn:
            cursor = conn.execute(
                """INSERT INTO turns
                (user_message, reply, mode, model, iterations, trace_json, status, error)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    user_message,
                    reply,
                    mode,
                    model,
                    iterations,
                    json.dumps(trace, ensure_ascii=False),
                    status,
                    error,
                ),
            )
            conn.commit()
            return int(cursor.lastrowid)

    def recent_turns(self, limit: int = 10) -> list[dict]:
        limit = max(1, min(int(limit), 50))
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT id, user_message, reply, mode, model, iterations, status, error, created_at
                FROM turns ORDER BY id DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [_read_turn_row(row) for row in rows]

    def turn(self, turn_id: int) -> dict | None:
        """Return one persisted turn with its full trace."""
        with self._connect() as conn:
            row = conn.execute(
                """SELECT id, user_message, reply, mode, model, iterations, status, error,
                created_at, trace_json FROM turns WHERE id = ?""",
                (turn_id,),
            ).fetchone()
        if row is None:
            return None
        turn = _read_turn_row(row)
        turn["turn_id"] = turn.pop("id")
        # Older traces can contain Python's NaN and Infinity tokens. Decode
        # them as missing values so browsers can still read the other events.
        try:
            trace = json.loads(turn.pop("trace_json"), parse_constant=lambda _: None)
        except (json.JSONDecodeError, UnicodeDecodeError, RecursionError, TypeError) as exc:
            raise CorruptTraceError("Saved turn trace is corrupt.") from exc
        if not isinstance(trace, list) or any(not isinstance(event, dict) for event in trace):
            raise CorruptTraceError("Saved turn trace is corrupt.")
        turn["trace"] = trace
        turn["tool_calls"] = sum(event.get("kind") == "tool" for event in trace)
        return turn
