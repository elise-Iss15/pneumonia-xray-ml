"""SQLite storage: every uploaded training image and every trained model version is recorded here."""
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from . import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS uploads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    path TEXT NOT NULL,
    label TEXT NOT NULL,
    uploaded_at TEXT NOT NULL,
    used_in_version INTEGER            -- NULL = pending (not yet used for training)
);
CREATE TABLE IF NOT EXISTS model_versions (
    version INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    trigger TEXT,                      -- manual | auto
    n_train INTEGER,
    n_new INTEGER,
    threshold REAL,
    promoted INTEGER,                  -- 1 = became the live model
    val_pr_auc_before REAL,
    val_pr_auc_after REAL,
    metrics_json TEXT,
    notes TEXT
);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect():
    config.DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with connect() as c:
        c.executescript(SCHEMA)


def add_upload(filename: str, path: str, label: str):
    with connect() as c:
        c.execute("INSERT INTO uploads (filename, path, label, uploaded_at) VALUES (?,?,?,?)",
                  (filename, path, label, now()))


def upload_counts() -> dict:
    with connect() as c:
        r = c.execute("SELECT COUNT(*) total, SUM(used_in_version IS NULL) pending FROM uploads").fetchone()
    return {"total": r["total"] or 0, "pending": r["pending"] or 0}


def pending_upload_ids() -> list:
    with connect() as c:
        return [r["id"] for r in c.execute("SELECT id FROM uploads WHERE used_in_version IS NULL")]


def mark_uploads_used(ids: list, version: int):
    if not ids:
        return
    with connect() as c:
        c.executemany("UPDATE uploads SET used_in_version=? WHERE id=?", [(version, i) for i in ids])


def recent_uploads(limit: int = 20) -> list:
    with connect() as c:
        return [dict(r) for r in c.execute("SELECT * FROM uploads ORDER BY id DESC LIMIT ?", (limit,))]


def next_version() -> int:
    with connect() as c:
        r = c.execute("SELECT MAX(version) v FROM model_versions").fetchone()
    return (r["v"] or 0) + 1


def add_model_version(version, trigger, n_train, n_new, threshold, promoted, before, after, metrics, notes=""):
    with connect() as c:
        c.execute("INSERT INTO model_versions VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                  (version, now(), trigger, n_train, n_new, threshold, int(promoted), before, after,
                   json.dumps(metrics), notes))


def list_model_versions() -> list:
    with connect() as c:
        rows = [dict(r) for r in c.execute("SELECT * FROM model_versions ORDER BY version DESC")]
    for r in rows:
        r["metrics"] = json.loads(r.pop("metrics_json") or "{}")
    return rows
