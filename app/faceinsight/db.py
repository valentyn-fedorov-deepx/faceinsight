"""Сховище: SQLite поруч із програмою. Лише числа й текст - жодного відео та зображень облич у базі.

Схема зростає міграціями поверх бази попередньої версії, тож старі зустрічі лишаються доступні.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid

from . import config

MIGRATIONS = [
    # 1: база попередньої версії (сервіс у WSL)
    """
    CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, meet_id TEXT, title TEXT, consent_mode TEXT,
        started_at REAL, ended_at REAL);
    CREATE TABLE IF NOT EXISTS participants (session_id TEXT, participant_id TEXT, display_name TEXT, consent INTEGER,
        PRIMARY KEY (session_id, participant_id));
    CREATE TABLE IF NOT EXISTS frames (session_id TEXT, participant_id TEXT, ts REAL, emotion TEXT, zone TEXT,
        speaking INTEGER, emotions TEXT, aus TEXT, head TEXT, gaze TEXT, signals TEXT);
    CREATE INDEX IF NOT EXISTS frames_session ON frames (session_id, ts);
    CREATE TABLE IF NOT EXISTS captions (session_id TEXT, ts REAL, speaker TEXT, text TEXT);
    CREATE INDEX IF NOT EXISTS captions_session ON captions (session_id, ts);
    """,
    # 2: утиліта - джерело, стан, медіа сесії; чий рядок стенограми; черга задач; налаштування
    """
    ALTER TABLE sessions ADD COLUMN source TEXT;
    ALTER TABLE sessions ADD COLUMN status TEXT;
    ALTER TABLE sessions ADD COLUMN media TEXT;
    ALTER TABLE sessions ADD COLUMN emotions INTEGER DEFAULT 1;
    ALTER TABLE participants ADD COLUMN number INTEGER;
    ALTER TABLE captions ADD COLUMN end_ts REAL;
    ALTER TABLE captions ADD COLUMN participant_id TEXT;
    CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, session_id TEXT, participant_id TEXT, kind TEXT,
        status TEXT, progress REAL, message TEXT, created_at REAL, started_at REAL, finished_at REAL, payload TEXT);
    CREATE INDEX IF NOT EXISTS jobs_session ON jobs (session_id);
    CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT);
    """,
]

DEFAULT_SETTINGS = {
    "emotions": "all",          # all | self | off - чиї вирази облич аналізувати
    "speech": "on",             # on | off - розпізнавання мови
    "language": "auto",         # auto (українська/англійська) | uk | en
    "avatars": "auto",          # auto | off - будувати 3D-аватари після сесії
    "keep_frames_days": "30",   # скільки тримати кропи облич (для 3D); метрики лишаються
}


class Database:
    def __init__(self, path=config.DB_PATH):
        self.connection = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.lock = threading.RLock()
        self._migrate()

    def _migrate(self):
        with self.lock:
            version = self.connection.execute("PRAGMA user_version").fetchone()[0]
            if version == 0 and self.connection.execute(
                    "SELECT name FROM sqlite_master WHERE name='sessions'").fetchone():
                version = 1 if not self._has_column("sessions", "source") else 2
            for number, script in enumerate(MIGRATIONS[version:], start=version + 1):
                for statement in [s.strip() for s in script.split(";") if s.strip()]:
                    try:
                        self.connection.execute(statement)
                    except sqlite3.OperationalError as error:
                        if "duplicate column" not in str(error):
                            raise
                self.connection.execute(f"PRAGMA user_version={number}")
            self.connection.commit()

    def _has_column(self, table: str, column: str) -> bool:
        return any(row[1] == column for row in self.connection.execute(f"PRAGMA table_info({table})"))

    def query(self, sql: str, args=()) -> list:
        with self.lock:
            return [dict(row) for row in self.connection.execute(sql, args).fetchall()]

    def one(self, sql: str, args=()):
        rows = self.query(sql, args)
        return rows[0] if rows else None

    def execute(self, sql: str, args=(), commit: bool = True) -> int:
        """Повертає id вставленого рядка (для INSERT)."""
        with self.lock:
            cursor = self.connection.execute(sql, args)
            if commit:
                self.connection.commit()
            return cursor.lastrowid

    def commit(self):
        with self.lock:
            self.connection.commit()

    # ---------- сесії
    def create_session(self, title: str, source: str, emotions: bool = True, meet_id: str = "") -> str:
        session_id = uuid.uuid4().hex[:12]
        self.execute("INSERT INTO sessions (id, meet_id, title, consent_mode, started_at, source, status, emotions) "
                     "VALUES (?,?,?,?,?,?,?,?)",
                     (session_id, meet_id, title, "self", time.time(), source, "live", int(emotions)))
        return session_id

    def session(self, session_id: str):
        return self.one("SELECT * FROM sessions WHERE id=?", (session_id,))

    def update_session(self, session_id: str, **fields):
        if fields:
            names = ", ".join(f"{key}=?" for key in fields)
            self.execute(f"UPDATE sessions SET {names} WHERE id=?", (*fields.values(), session_id))

    def sessions(self, limit: int = 200) -> list:
        return self.query(
            "SELECT s.*, (SELECT COUNT(*) FROM frames f WHERE f.session_id=s.id) AS frames, "
            "(SELECT COUNT(DISTINCT participant_id) FROM frames f WHERE f.session_id=s.id) AS people, "
            "(SELECT MAX(ts) FROM frames f WHERE f.session_id=s.id) AS last_ts "
            "FROM sessions s ORDER BY started_at DESC LIMIT ?", (limit,))

    def delete_session(self, session_id: str):
        with self.lock:
            for table in ("frames", "captions", "participants", "jobs"):
                self.connection.execute(f"DELETE FROM {table} WHERE session_id=?", (session_id,))
            self.connection.execute("DELETE FROM sessions WHERE id=?", (session_id,))
            self.connection.commit()

    # ---------- учасники
    def set_participant(self, session_id: str, participant_id: str, name: str | None = None, number: int | None = None):
        with self.lock:
            existing = self.connection.execute(
                "SELECT display_name, number FROM participants WHERE session_id=? AND participant_id=?",
                (session_id, participant_id)).fetchone()
            if existing:
                if name is not None or number is not None:
                    self.connection.execute(
                        "UPDATE participants SET display_name=COALESCE(?, display_name), number=COALESCE(?, number) "
                        "WHERE session_id=? AND participant_id=?", (name, number, session_id, participant_id))
            else:
                self.connection.execute(
                    "INSERT INTO participants (session_id, participant_id, display_name, consent, number) "
                    "VALUES (?,?,?,?,?)", (session_id, participant_id, name, 1, number))
            self.connection.commit()

    def participants(self, session_id: str) -> list:
        return self.query("SELECT * FROM participants WHERE session_id=? ORDER BY number, participant_id", (session_id,))

    # ---------- кадри й мова
    def add_frame(self, session_id: str, participant_id: str, ts: float, result: dict):
        gaze = dict(result.get("gaze") or {}, zone=result.get("zone"))
        if "centre" in gaze:  # стара назва поля, щоб звіти бачили й нові, й старі кадри однаково
            gaze["центр"] = gaze["centre"]
        signals = {"говорить": bool(result.get("speaking")), "моргання": result.get("blink"),
                   "калібровано": result.get("calibrated"), "причини": result.get("reasons"),
                   "рамка": result.get("rect")}
        emotion = result.get("emotion") if result.get("found") else "немає обличчя"
        with self.lock:
            self.connection.execute(
                "INSERT INTO frames (session_id, participant_id, ts, emotion, zone, speaking, emotions, aus, head, "
                "gaze, signals) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (session_id, participant_id, ts, emotion, result.get("zone"), int(bool(result.get("speaking"))),
                 json.dumps(result.get("emotions") or {}, ensure_ascii=False),
                 json.dumps(result.get("aus") or {}, ensure_ascii=False),
                 json.dumps(result.get("head") or {}, ensure_ascii=False),
                 json.dumps(gaze, ensure_ascii=False), json.dumps(signals, ensure_ascii=False)))

    def frames(self, session_id: str, participant_id: str | None = None) -> list:
        if participant_id:
            return self.query("SELECT * FROM frames WHERE session_id=? AND participant_id=? ORDER BY ts",
                              (session_id, participant_id))
        return self.query("SELECT * FROM frames WHERE session_id=? ORDER BY ts", (session_id,))

    def add_caption(self, session_id: str, ts: float, speaker: str, text: str, end_ts: float | None = None,
                    participant_id: str | None = None) -> int:
        return self.execute("INSERT INTO captions (session_id, ts, speaker, text, end_ts, participant_id) "
                            "VALUES (?,?,?,?,?,?)", (session_id, ts, speaker, text, end_ts, participant_id))

    def update_caption(self, caption_id: int, speaker: str, text: str, participant_id: str | None = None):
        self.execute("UPDATE captions SET speaker=?, text=?, participant_id=? WHERE rowid=?",
                     (speaker, text, participant_id, caption_id))

    def captions(self, session_id: str) -> list:
        return self.query("SELECT * FROM captions WHERE session_id=? ORDER BY ts", (session_id,))

    # ---------- задачі
    def add_job(self, session_id: str, kind: str, participant_id: str | None = None, payload: dict | None = None) -> str:
        job_id = uuid.uuid4().hex[:10]
        self.execute("INSERT INTO jobs (id, session_id, participant_id, kind, status, progress, message, created_at, "
                     "payload) VALUES (?,?,?,?,?,?,?,?,?)",
                     (job_id, session_id, participant_id, kind, "queued", 0.0, "", time.time(),
                      json.dumps(payload or {}, ensure_ascii=False)))
        return job_id

    def update_job(self, job_id: str, **fields):
        if fields:
            names = ", ".join(f"{key}=?" for key in fields)
            self.execute(f"UPDATE jobs SET {names} WHERE id=?", (*fields.values(), job_id))

    def jobs(self, session_id: str | None = None, status: str | None = None) -> list:
        sql, args = "SELECT * FROM jobs WHERE 1=1", []
        if session_id:
            sql, args = sql + " AND session_id=?", args + [session_id]
        if status:
            sql, args = sql + " AND status=?", args + [status]
        return self.query(sql + " ORDER BY created_at", args)

    # ---------- налаштування
    def settings(self) -> dict:
        stored = {row["key"]: row["value"] for row in self.query("SELECT key, value FROM settings")}
        return {**DEFAULT_SETTINGS, **stored}

    def set_setting(self, key: str, value: str):
        if key not in DEFAULT_SETTINGS:
            raise KeyError(key)
        self.execute("INSERT INTO settings (key, value) VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                     (key, str(value)))


db = Database()
