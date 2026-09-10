"""
Database - SQLite storage for analysis results.
"""
import sqlite3
import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional


DB_PATH = Path(__file__).parent.parent / "data" / "plagiarism_results.db"


def init_db():
    """Initialize the SQLite database and create tables if they don't exist."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS analysis_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            analyzed_at TEXT NOT NULL,
            word_count INTEGER,
            overall_similarity REAL,
            risk_level TEXT,
            exact_match_count INTEGER,
            semantic_match_count INTEGER,
            reference_docs_found INTEGER,
            ai_provider TEXT,
            ai_summary TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()
    conn.close()


def save_result(
    filename: str,
    word_count: int,
    overall_similarity: float,
    risk_level: str,
    exact_match_count: int,
    semantic_match_count: int,
    reference_docs_found: int,
    ai_provider: str,
    ai_summary: str,
) -> int:
    """
    Save an analysis result to the database.

    Returns:
        The inserted row ID.
    """
    init_db()
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO analysis_results (
            filename, analyzed_at, word_count, overall_similarity,
            risk_level, exact_match_count, semantic_match_count,
            reference_docs_found, ai_provider, ai_summary
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        filename,
        datetime.now().isoformat(),
        word_count,
        round(overall_similarity, 2),
        risk_level,
        exact_match_count,
        semantic_match_count,
        reference_docs_found,
        ai_provider,
        ai_summary[:1000],  # Limit summary length
    ))
    conn.commit()
    row_id = cursor.lastrowid
    conn.close()
    return row_id


def get_recent_results(limit: int = 10) -> List[dict]:
    """
    Fetch the most recent analysis results.

    Returns:
        List of result dicts.
    """
    init_db()
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("""
        SELECT * FROM analysis_results
        ORDER BY created_at DESC
        LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]


def get_result_by_id(result_id: int) -> Optional[dict]:
    """Fetch a single result by ID."""
    init_db()
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM analysis_results WHERE id = ?", (result_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None
