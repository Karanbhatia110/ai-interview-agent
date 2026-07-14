"""SQLite persistence for completed interview sessions (session history).

This is separate from LangGraph's own checkpointer (which handles pausing
the graph mid-interview via interrupt()). This DB only stores the final,
completed report for each session so past results can be listed/reviewed.
"""
import json
import sqlite3
from datetime import datetime, timezone

DB_PATH = "interview_history.db"


def init_db(db_path: str = DB_PATH) -> None:
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            role TEXT,
            difficulty TEXT,
            average_score REAL,
            readiness_score INTEGER,
            report_json TEXT,
            created_at TEXT
        )
        """
    )
    conn.commit()
    conn.close()


def save_session(session_id: str, role: str, difficulty: str, report: dict,
                  db_path: str = DB_PATH) -> None:
    conn = sqlite3.connect(db_path)
    conn.execute(
        """INSERT OR REPLACE INTO sessions
           (session_id, role, difficulty, average_score, readiness_score, report_json, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (
            session_id, role, difficulty,
            report["average_score"], report["interview_readiness_score"],
            json.dumps(report), datetime.now(timezone.utc).isoformat(),
        ),
    )
    conn.commit()
    conn.close()


def list_sessions(db_path: str = DB_PATH) -> list[dict]:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """SELECT session_id, role, difficulty, average_score, readiness_score, created_at
           FROM sessions ORDER BY created_at DESC"""
    ).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def get_session_report(session_id: str, db_path: str = DB_PATH) -> dict | None:
    conn = sqlite3.connect(db_path)
    row = conn.execute(
        "SELECT report_json FROM sessions WHERE session_id = ?", (session_id,)
    ).fetchone()
    conn.close()
    return json.loads(row[0]) if row else None
