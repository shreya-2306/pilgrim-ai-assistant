"""SQLite storage for customer queries handled by the automation module."""
import sqlite3
from datetime import datetime
from pathlib import Path

import pandas as pd

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "tickets.db"


def _conn():
    DB_PATH.parent.mkdir(exist_ok=True)
    return sqlite3.connect(DB_PATH)


def init_db():
    with _conn() as c:
        c.execute(
            """CREATE TABLE IF NOT EXISTS tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT,
                message TEXT,
                category TEXT,
                priority TEXT,
                sentiment TEXT,
                reply TEXT,
                source TEXT
            )"""
        )


def save_ticket(message, category, priority, sentiment, reply, source):
    init_db()
    with _conn() as c:
        c.execute(
            "INSERT INTO tickets (created_at, message, category, priority, sentiment, reply, source)"
            " VALUES (?,?,?,?,?,?,?)",
            (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), message, category,
             priority, sentiment, reply, source),
        )


def load_tickets() -> pd.DataFrame:
    init_db()
    with _conn() as c:
        return pd.read_sql_query("SELECT * FROM tickets ORDER BY id DESC", c)


def clear_tickets():
    init_db()
    with _conn() as c:
        c.execute("DELETE FROM tickets")
