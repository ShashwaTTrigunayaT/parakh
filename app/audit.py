"""Audit log helpers (Section 3.8)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

from .store import get_connection, init_db


def log_event(
    actor: str,
    action: str,
    payload: Dict[str, Any],
    db_path: str | Path | None = None,
) -> int:
    """Append an immutable audit row and return its ID."""
    init_db(db_path)
    ts = datetime.now(timezone.utc).isoformat()
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO audit (timestamp, actor, action, payload_json) VALUES (?, ?, ?, ?)",
            (ts, actor, action, json.dumps(payload, ensure_ascii=False)),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_recent_events(limit: int = 20, db_path: str | Path | None = None) -> List[Dict[str, Any]]:
    """Return the most recent audit log rows."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        rows = conn.execute(
            "SELECT id, timestamp, actor, action, payload_json FROM audit ORDER BY id DESC LIMIT ?",
            (max(1, min(limit, 200)),),
        ).fetchall()
    return [
        {
            "id": row["id"],
            "timestamp": row["timestamp"],
            "actor": row["actor"],
            "action": row["action"],
            "payload": json.loads(row["payload_json"]),
        }
        for row in rows
    ]
