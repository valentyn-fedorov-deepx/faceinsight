"""Сховище сесій FaceInsight: SQLite зі стандартної бібліотеки (вихідний порт IAnalysisRepository з ЛР4).

У базу лягають ЛИШЕ числові параметри кадрів і текст субтитрів - жодного відео й жодних зображень облич.
Це і вимога приватності з НФВ, і практичність: година зустрічі з трьома учасниками - це близько 50 тисяч
рядків, а не десятки гігабайтів.
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[1] / "data" / "faceinsight.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    meet_id TEXT,
    title TEXT,
    consent_mode TEXT,
    started_at REAL,
    ended_at REAL
);
CREATE TABLE IF NOT EXISTS participants (
    session_id TEXT, participant_id TEXT, display_name TEXT, consent INTEGER,
    PRIMARY KEY (session_id, participant_id)
);
CREATE TABLE IF NOT EXISTS frames (
    session_id TEXT, participant_id TEXT, ts REAL,
    emotion TEXT, zone TEXT, speaking INTEGER,
    emotions TEXT, aus TEXT, head TEXT, gaze TEXT, signals TEXT
);
CREATE INDEX IF NOT EXISTS frames_session ON frames (session_id, ts);
CREATE TABLE IF NOT EXISTS captions (
    session_id TEXT, ts REAL, speaker TEXT, text TEXT
);
CREATE INDEX IF NOT EXISTS captions_session ON captions (session_id, ts);
"""


class Storage:
    def __init__(self, path: Path = DB_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self.connection.executescript(SCHEMA)
        self.connection.commit()

    def start_session(self, meet_id: str, title: str, consent_mode: str) -> str:
        session_id = uuid.uuid4().hex[:12]
        self.connection.execute("INSERT INTO sessions (id, meet_id, title, consent_mode, started_at) VALUES (?,?,?,?,?)",
                                (session_id, meet_id, title, consent_mode, time.time()))
        self.connection.commit()
        return session_id

    def stop_session(self, session_id: str):
        self.connection.execute("UPDATE sessions SET ended_at=? WHERE id=?", (time.time(), session_id))
        self.connection.commit()

    def set_participant(self, session_id: str, participant_id: str, display_name: str, consent: bool):
        self.connection.execute(
            "INSERT INTO participants (session_id, participant_id, display_name, consent) VALUES (?,?,?,?) "
            "ON CONFLICT(session_id, participant_id) DO UPDATE SET display_name=excluded.display_name, "
            "consent=excluded.consent",
            (session_id, participant_id, display_name, int(consent)))
        self.connection.commit()

    def add_frame(self, session_id: str, participant_id: str, ts: float, result: dict):
        self.connection.execute(
            "INSERT INTO frames (session_id, participant_id, ts, emotion, zone, speaking, emotions, aus, head, gaze, "
            "signals) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (session_id, participant_id, ts, result.get("emotion"), (result.get("gaze") or {}).get("zone"),
             int(bool((result.get("signals") or {}).get("говорить"))), json.dumps(result.get("emotions"), ensure_ascii=False),
             json.dumps(result.get("aus"), ensure_ascii=False), json.dumps(result.get("head"), ensure_ascii=False),
             json.dumps(result.get("gaze"), ensure_ascii=False), json.dumps(result.get("signals"), ensure_ascii=False)))

    def add_caption(self, session_id: str, ts: float, speaker: str, text: str):
        self.connection.execute("INSERT INTO captions (session_id, ts, speaker, text) VALUES (?,?,?,?)",
                                (session_id, ts, speaker, text))
        self.connection.commit()

    def commit(self):
        self.connection.commit()

    def delete_session(self, session_id: str):
        """Повне видалення сесії - вимога приватності: людина має могти прибрати свої дані одним рухом."""
        for table in ("frames", "captions", "participants", "sessions"):
            column = "id" if table == "sessions" else "session_id"
            self.connection.execute(f"DELETE FROM {table} WHERE {column}=?", (session_id,))
        self.connection.commit()

    def sessions(self, limit: int = 50) -> list:
        rows = self.connection.execute(
            "SELECT s.*, (SELECT COUNT(*) FROM frames f WHERE f.session_id=s.id) AS frames, "
            "(SELECT COUNT(*) FROM captions c WHERE c.session_id=s.id) AS captions "
            "FROM sessions s ORDER BY started_at DESC LIMIT ?", (limit,)).fetchall()
        return [dict(row) for row in rows]

    def session(self, session_id: str) -> dict | None:
        row = self.connection.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
        return dict(row) if row else None

    def frames(self, session_id: str, participant_id: str | None = None) -> list:
        query = "SELECT * FROM frames WHERE session_id=?"
        args = [session_id]
        if participant_id:
            query += " AND participant_id=?"
            args.append(participant_id)
        return [dict(row) for row in self.connection.execute(query + " ORDER BY ts", args).fetchall()]

    def captions(self, session_id: str) -> list:
        return [dict(row) for row in self.connection.execute(
            "SELECT * FROM captions WHERE session_id=? ORDER BY ts", (session_id,)).fetchall()]

    def participants(self, session_id: str) -> list:
        return [dict(row) for row in self.connection.execute(
            "SELECT * FROM participants WHERE session_id=?", (session_id,)).fetchall()]
