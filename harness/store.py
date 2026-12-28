"""SQLite persistence for chat threads, turns, and execution items."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

TURN_STATUSES = ("running", "completed", "failed", "cancelled", "interrupted")
_SKIP_PAYLOAD_KEYS = {
    "client",
    "task_handle",
    "response_fn",
    "execute_tool",
    "execute_patch",
    "on_step",
    "on_before_finish",
    "runtime",
    "api_key",
    "openai_api_key",
    "llama_parse_api_key",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def open_store(path: Path) -> dict:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    connection.execute("PRAGMA journal_mode = WAL")
    store = {"path": path, "connection": connection}
    _init_schema(store)
    mark_stale_running_turns(store)
    return store


def close_store(store: dict) -> None:
    connection = store.get("connection")
    if connection is not None:
        connection.close()
        store["connection"] = None


def create_conversation(store: dict, *, workspace_path: str, title: str = "") -> dict:
    now = utc_now()
    thread = {
        "thread_id": str(uuid4()),
        "title": title.strip() or "محادثة جديدة",
        "created_at": now,
        "updated_at": now,
        "workspace_path": str(workspace_path),
    }
    store["connection"].execute(
        """
        INSERT INTO threads (thread_id, title, created_at, updated_at, workspace_path)
        VALUES (?, ?, ?, ?, ?)
        """,
        (
            thread["thread_id"],
            thread["title"],
            thread["created_at"],
            thread["updated_at"],
            thread["workspace_path"],
        ),
    )
    store["connection"].commit()
    return thread


def list_conversations(store: dict) -> list[dict]:
    rows = store["connection"].execute(
        """
        SELECT thread_id, title, created_at, updated_at, workspace_path
        FROM threads
        ORDER BY updated_at DESC, created_at DESC
        """
    ).fetchall()
    return [dict(row) for row in rows]


def get_conversation(store: dict, thread_id: str) -> dict:
    row = store["connection"].execute(
        """
        SELECT thread_id, title, created_at, updated_at, workspace_path
        FROM threads
        WHERE thread_id = ?
        """,
        (thread_id,),
    ).fetchone()
    if row is None:
        raise KeyError(f"Conversation not found: {thread_id}")
    return dict(row)


def rename_conversation(store: dict, thread_id: str, title: str) -> dict:
    title = title.strip()
    if not title:
        raise ValueError("Title is empty.")
    get_conversation(store, thread_id)
    now = utc_now()
    store["connection"].execute(
        "UPDATE threads SET title = ?, updated_at = ? WHERE thread_id = ?",
        (title, now, thread_id),
    )
    store["connection"].commit()
    return get_conversation(store, thread_id)


def touch_conversation(store: dict, thread_id: str) -> None:
    store["connection"].execute(
        "UPDATE threads SET updated_at = ? WHERE thread_id = ?",
        (utc_now(), thread_id),
    )
    store["connection"].commit()


def start_turn(store: dict, thread_id: str, user_message: str) -> dict:
    get_conversation(store, thread_id)
    turn = {
        "turn_id": str(uuid4()),
        "thread_id": thread_id,
        "status": "running",
        "started_at": utc_now(),
        "completed_at": None,
        "user_message": user_message,
        "final_response": None,
    }
    store["connection"].execute(
        """
        INSERT INTO turns (
            turn_id, thread_id, status, started_at, completed_at, user_message, final_response
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            turn["turn_id"],
            turn["thread_id"],
            turn["status"],
            turn["started_at"],
            turn["completed_at"],
            turn["user_message"],
            turn["final_response"],
        ),
    )
    store["connection"].commit()
    touch_conversation(store, thread_id)
    return turn


def finish_turn(
    store: dict,
    turn_id: str,
    status: str,
    *,
    final_response: str | None = None,
) -> dict:
    if status not in TURN_STATUSES or status == "running":
        raise ValueError(f"Invalid finished turn status: {status}")
    turn = get_turn(store, turn_id)
    completed_at = utc_now()
    store["connection"].execute(
        """
        UPDATE turns
        SET status = ?, completed_at = ?, final_response = ?
        WHERE turn_id = ?
        """,
        (status, completed_at, final_response, turn_id),
    )
    store["connection"].commit()
    touch_conversation(store, turn["thread_id"])
    return get_turn(store, turn_id)


def get_turn(store: dict, turn_id: str) -> dict:
    row = store["connection"].execute(
        """
        SELECT turn_id, thread_id, status, started_at, completed_at, user_message, final_response
        FROM turns
        WHERE turn_id = ?
        """,
        (turn_id,),
    ).fetchone()
    if row is None:
        raise KeyError(f"Turn not found: {turn_id}")
    return dict(row)


def list_turns(store: dict, thread_id: str) -> list[dict]:
    rows = store["connection"].execute(
        """
        SELECT turn_id, thread_id, status, started_at, completed_at, user_message, final_response
        FROM turns
        WHERE thread_id = ?
        ORDER BY started_at ASC, rowid ASC
        """,
        (thread_id,),
    ).fetchall()
    return [dict(row) for row in rows]


def list_completed_turns(store: dict, thread_id: str) -> list[dict]:
    return [turn for turn in list_turns(store, thread_id) if turn["status"] == "completed"]


def last_completed_exchange(store: dict, thread_id: str) -> dict | None:
    turns = list_completed_turns(store, thread_id)
    if not turns:
        return None
    return turns[-1]


def append_item(
    store: dict,
    *,
    turn_id: str,
    thread_id: str,
    agent_id: str,
    parent_id: str | None,
    item_type: str,
    payload: dict[str, Any],
) -> dict:
    seq = _next_seq(store, turn_id)
    item = {
        "turn_id": turn_id,
        "thread_id": thread_id,
        "agent_id": agent_id,
        "parent_id": parent_id,
        "seq": seq,
        "item_type": item_type,
        "payload": _safe_payload(payload),
        "created_at": utc_now(),
    }
    store["connection"].execute(
        """
        INSERT INTO items (
            turn_id, thread_id, agent_id, parent_id, seq, item_type, payload, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            item["turn_id"],
            item["thread_id"],
            item["agent_id"],
            item["parent_id"],
            item["seq"],
            item["item_type"],
            json.dumps(item["payload"], ensure_ascii=False),
            item["created_at"],
        ),
    )
    store["connection"].commit()
    return item


def list_items(store: dict, turn_id: str) -> list[dict]:
    rows = store["connection"].execute(
        """
        SELECT turn_id, thread_id, agent_id, parent_id, seq, item_type, payload, created_at
        FROM items
        WHERE turn_id = ?
        ORDER BY seq ASC
        """,
        (turn_id,),
    ).fetchall()
    items = []
    for row in rows:
        item = dict(row)
        item["payload"] = json.loads(item["payload"])
        items.append(item)
    return items


def mark_stale_running_turns(store: dict) -> None:
    now = utc_now()
    store["connection"].execute(
        """
        UPDATE turns
        SET status = 'interrupted', completed_at = ?
        WHERE status = 'running'
        """,
        (now,),
    )
    store["connection"].commit()


def title_from_message(text: str, limit: int = 72) -> str:
    line = " ".join((text or "").strip().split())
    if not line:
        return "محادثة جديدة"
    if len(line) <= limit:
        return line
    return line[: limit - 1].rstrip() + "…"


def _init_schema(store: dict) -> None:
    store["connection"].executescript(
        """
        CREATE TABLE IF NOT EXISTS threads (
            thread_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            workspace_path TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS turns (
            turn_id TEXT PRIMARY KEY,
            thread_id TEXT NOT NULL,
            status TEXT NOT NULL,
            started_at TEXT NOT NULL,
            completed_at TEXT,
            user_message TEXT NOT NULL,
            final_response TEXT,
            FOREIGN KEY(thread_id) REFERENCES threads(thread_id)
        );

        CREATE TABLE IF NOT EXISTS items (
            item_id INTEGER PRIMARY KEY AUTOINCREMENT,
            turn_id TEXT NOT NULL,
            thread_id TEXT NOT NULL,
            agent_id TEXT NOT NULL,
            parent_id TEXT,
            seq INTEGER NOT NULL,
            item_type TEXT NOT NULL,
            payload TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY(turn_id) REFERENCES turns(turn_id)
        );

        CREATE INDEX IF NOT EXISTS idx_threads_updated ON threads(updated_at DESC);
        CREATE INDEX IF NOT EXISTS idx_turns_thread ON turns(thread_id, started_at);
        CREATE INDEX IF NOT EXISTS idx_items_turn ON items(turn_id, seq);
        """
    )
    store["connection"].commit()


def _next_seq(store: dict, turn_id: str) -> int:
    row = store["connection"].execute(
        "SELECT COALESCE(MAX(seq), 0) AS seq FROM items WHERE turn_id = ?",
        (turn_id,),
    ).fetchone()
    return int(row["seq"]) + 1


def _safe_payload(payload: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}
    for key, value in payload.items():
        if key in _SKIP_PAYLOAD_KEYS:
            continue
        cleaned[key] = _json_safe(value)
    return cleaned


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
            if str(key) not in _SKIP_PAYLOAD_KEYS
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return str(value)
