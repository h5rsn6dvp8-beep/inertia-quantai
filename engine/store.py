"""Small persistence layer: SQLite by default, PostgreSQL when DATABASE_URL is set."""
from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR") or ROOT / "data")

SCHEMA = [
    "CREATE TABLE IF NOT EXISTS filings (ticker TEXT, form TEXT, filing_date TEXT, accession TEXT, company TEXT, url TEXT, chunks TEXT, PRIMARY KEY (ticker, form))",
    "CREATE TABLE IF NOT EXISTS vault (id TEXT PRIMARY KEY, token TEXT NOT NULL, blob TEXT NOT NULL, rev INTEGER NOT NULL, updated DOUBLE PRECISION NOT NULL)",
    "CREATE TABLE IF NOT EXISTS alerts (id TEXT PRIMARY KEY, owner TEXT NOT NULL, symbol TEXT NOT NULL, kind TEXT NOT NULL, level DOUBLE PRECISION NOT NULL, lang TEXT NOT NULL, push TEXT, created DOUBLE PRECISION NOT NULL, fired DOUBLE PRECISION, fired_value DOUBLE PRECISION)",
    "CREATE INDEX IF NOT EXISTS alerts_owner ON alerts (owner)",
    "CREATE TABLE IF NOT EXISTS settings (k TEXT PRIMARY KEY, v TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS uploads (id TEXT PRIMARY KEY, created DOUBLE PRECISION NOT NULL, name TEXT NOT NULL, chunks TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS daily_pick (d TEXT PRIMARY KEY, payload TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS daily_result (d TEXT NOT NULL, edge DOUBLE PRECISION NOT NULL)",
    "CREATE INDEX IF NOT EXISTS daily_result_d ON daily_result (d)",
    "CREATE TABLE IF NOT EXISTS track (d TEXT NOT NULL, symbol TEXT NOT NULL, signal TEXT NOT NULL, price DOUBLE PRECISION NOT NULL, logged DOUBLE PRECISION NOT NULL, PRIMARY KEY (d, symbol))",
    "CREATE TABLE IF NOT EXISTS claims (id TEXT PRIMARY KEY, payload TEXT NOT NULL, hits INTEGER NOT NULL, created DOUBLE PRECISION NOT NULL, checked DOUBLE PRECISION NOT NULL)",
    "CREATE TABLE IF NOT EXISTS usage (d TEXT NOT NULL, k TEXT NOT NULL, n INTEGER NOT NULL, PRIMARY KEY (d, k))",
    "CREATE TABLE IF NOT EXISTS games (id TEXT PRIMARY KEY, d TEXT NOT NULL, parent TEXT, payload TEXT NOT NULL, created DOUBLE PRECISION NOT NULL)",
    "CREATE INDEX IF NOT EXISTS games_parent ON games (parent)",
    "CREATE TABLE IF NOT EXISTS reminders (id TEXT PRIMARY KEY, owner TEXT NOT NULL, kind TEXT NOT NULL, ref TEXT NOT NULL, due DOUBLE PRECISION NOT NULL, lang TEXT NOT NULL, push TEXT NOT NULL, state TEXT, created DOUBLE PRECISION NOT NULL)",
    "CREATE INDEX IF NOT EXISTS reminders_owner ON reminders (owner)",
    "CREATE TABLE IF NOT EXISTS classes (code TEXT PRIMARY KEY, secret TEXT NOT NULL, charts INTEGER NOT NULL, created DOUBLE PRECISION NOT NULL)",
    "CREATE TABLE IF NOT EXISTS class_members (code TEXT NOT NULL, nick TEXT NOT NULL, who TEXT NOT NULL, PRIMARY KEY (code, nick))",
    "CREATE TABLE IF NOT EXISTS class_results (code TEXT NOT NULL, nick TEXT NOT NULL, n INTEGER NOT NULL, payload TEXT NOT NULL, PRIMARY KEY (code, nick, n))",
]


class Store:
    def __init__(self, url: str | None = None):
        self.url = url if url is not None else os.getenv("DATABASE_URL", "")
        self.pg = self.url.startswith(("postgres://", "postgresql://"))
        self._lock = threading.RLock()
        self._con = None
        for q in SCHEMA:
            self.run(q)

    @property
    def kind(self) -> str:
        return "postgres" if self.pg else "sqlite"

    def _connect(self):
        if self.pg:
            import psycopg

            return psycopg.connect(self.url.replace("postgres://", "postgresql://", 1), autocommit=True, connect_timeout=8, prepare_threshold=None)  # hosted poolers may not keep prepared statements
        path = self.url.removeprefix("sqlite:///") if self.url else str(DATA_DIR / "inertia.db")
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(path, check_same_thread=False, isolation_level=None, timeout=15)
        con.execute("PRAGMA journal_mode=WAL")
        return con

    def run(self, sql: str, args: tuple = ()) -> tuple[list[tuple], int]:
        """Executes one statement. Returns (rows, affected)."""
        with self._lock:
            for attempt in (0, 1):
                try:
                    if self._con is None:
                        self._con = self._connect()
                    cur = self._con.execute(sql.replace("?", "%s") if self.pg else sql, args)
                    return (cur.fetchall() if cur.description else []), cur.rowcount
                except Exception:
                    lost = self.pg and (self._con is None or self._con.closed)
                    if attempt or not lost:
                        raise
                    self._con = None  # hosted databases drop idle connections
        return [], 0

    def setting(self, k: str, make=None):
        rows, _ = self.run("SELECT v FROM settings WHERE k = ?", (k,))
        if rows:
            return rows[0][0]
        if make is None:
            return None
        self.run("INSERT INTO settings (k, v) VALUES (?, ?) ON CONFLICT (k) DO NOTHING", (k, make()))
        return self.setting(k)

    def put(self, k: str, v: str) -> None:
        self.run("INSERT INTO settings (k, v) VALUES (?, ?) ON CONFLICT (k) DO UPDATE SET v = excluded.v", (k, v))


_store = None
_guard = threading.Lock()


def store() -> Store:
    global _store
    with _guard:
        if _store is None:
            _store = Store()
    return _store
