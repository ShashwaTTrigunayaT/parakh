"""SQLite schema and connection helpers (Section 3.2)."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "prototype.db"

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS candidates (
    id TEXT PRIMARY KEY,
    synthetic_name TEXT NOT NULL,
    city TEXT NOT NULL,
    willing_to_relocate INTEGER NOT NULL DEFAULT 0,
    current_ctc_lpa REAL NOT NULL,
    expected_ctc_lpa REAL NOT NULL,
    notice_days INTEGER NOT NULL,
    total_exp_years REAL NOT NULL,
    current_title TEXT NOT NULL,
    skills_json TEXT NOT NULL,
    cv_text TEXT NOT NULL,
    embedding BLOB
);

CREATE TABLE IF NOT EXISTS cv_lines (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    candidate_id TEXT NOT NULL,
    line_no INTEGER NOT NULL,
    section TEXT NOT NULL CHECK(section IN ('summary', 'skills', 'experience', 'education')),
    text TEXT NOT NULL,
    FOREIGN KEY (candidate_id) REFERENCES candidates(id)
);

CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS recruiter_notes (
    brief_key TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'To Call',
    call_note TEXT NOT NULL DEFAULT '',
    checked_flags_json TEXT NOT NULL DEFAULT '[]',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (brief_key, candidate_id)
);

CREATE TABLE IF NOT EXISTS overrides (
    brief_key TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT 'Recruiter manual override',
    created_at TEXT NOT NULL,
    PRIMARY KEY (brief_key, candidate_id)
);
"""


def get_db_path(db_path: str | Path | None = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    env_path = os.environ.get("BTS_DB_PATH")
    return Path(env_path) if env_path else DEFAULT_DB_PATH


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = get_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str | Path | None = None) -> Path:
    path = get_db_path(db_path)
    with get_connection(path) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    return path
