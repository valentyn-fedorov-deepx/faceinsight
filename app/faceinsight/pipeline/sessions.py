"""Живі сесії: кадри й звук з вікна програми (камера, вікно дзвінка) або з розширення Meet.

Одна сесія = один потік кадрів (FaceTracker веде всіх людей у ньому) + звук. Після «Завершити»
сесія одразу має звіт; 3D-аватари будуються далі у фоні.
"""
from __future__ import annotations

import difflib
import queue
import re
import threading
import time
from collections import deque

import cv2
import numpy as np

from .. import bus
from ..analysis.face import FaceAnalyzer
from ..analysis.tracker import FaceTracker
from ..db import db
from ..speech import asr
from .recorder import CropRecorder

SOURCE_TITLES = {"camera": "Камера", "screen": "Дзвінок", "file": "Запис", "meet": "Google Meet"}
ECHO_SIMILAR = 0.75     # мікрофон і звук дзвінка сказали майже те саме - це луна з колонок


def emotions_allowed(source: str) -> bool:
    """Налаштування «чиї вирази аналізувати»: усіх, лише свої (камера) чи нічиї."""
    mode = db.settings().get("emotions", "all")
    return mode == "all" or (mode == "self" and source == "camera")


def default_title(source: str) -> str:
    return f"{SOURCE_TITLES.get(source, 'Сесія')} · {time.strftime('%d.%m %H:%M')}"


class LiveSession:
    def __init__(self, session_id: str, source: str, emotions: bool):
        self.id = session_id
        self.source = source
        self.emotions = emotions
        self.tracker = FaceTracker(source=source, emotions=emotions) if source in ("camera", "screen") else None
        self.analyzers: dict = {}          # режим Meet: окремий аналізатор на кожну плитку
        self.recorders: dict = {}
        self.known: set = set()
        self.lock = threading.Lock()
        self.audio_queue: queue.Queue = queue.Queue()
        self.recent: deque = deque(maxlen=40)   # останні репліки - щоб упізнати луну
        self.audio_thread = threading.Thread(target=self._audio_worker, daemon=True, name=f"audio-{session_id}")
        self.audio_thread.start()
        self.frames = 0
        self.started = time.time()

    # ---------- кадри
    def _register(self, participant_id: str, number: int | None, name: str | None = None):
        if participant_id not in self.known:
            self.known.add(participant_id)
            db.set_participant(self.id, participant_id, name, number)
            bus.publish("participant", session=self.id, participant=participant_id, number=number, name=name)

    def _record(self, participant_id: str, rgb: np.ndarray, rect, ts: float):
        recorder = self.recorders.get(participant_id)
        if recorder is None:
            recorder = self.recorders[participant_id] = CropRecorder(self.id, participant_id)
        recorder.add(rgb, rect, ts)

    def frame(self, rgb: np.ndarray, ts: float) -> list:
        """Кадр усього джерела (камера, вікно дзвінка): усі обличчя в ньому."""
        with self.lock:
            results = self.tracker.process(rgb, int(ts * 1000))
            for result in results:
                # перед камерою - сам користувач (трекер камери веде одну людину)
                self._register(result["key"], result["number"], "Ви" if self.source == "camera" else None)
                db.add_frame(self.id, result["key"], ts, result)
                if result["found"]:
                    self._record(result["key"], rgb, result["rect"], ts)
            self.frames += 1
            if self.frames % 20 == 0:
                db.commit()
        return results

    def tile(self, participant_id: str, name: str | None, rgb: np.ndarray, ts: float, record: bool = True) -> dict:
        """Кадр однієї плитки Meet (розширення): в ній одна людина, ім'я відоме з інтерфейсу Meet."""
        with self.lock:
            analyzer = self.analyzers.get(participant_id)
            if analyzer is None:
                analyzer = self.analyzers[participant_id] = FaceAnalyzer(emotions=self.emotions)
            self._register(participant_id, len(self.known) + 1, name)
            result = analyzer.analyze(rgb, int(ts * 1000))
            if result.get("found"):
                h, w = rgb.shape[:2]
                box = result.pop("box")
                result["rect"] = [box[0] / w, box[1] / h, box[2] / w, box[3] / h]
                if record:
                    self._record(participant_id, rgb, result["rect"], ts)
            db.add_frame(self.id, participant_id, ts, result)
            self.frames += 1
            if self.frames % 20 == 0:
                db.commit()
        return result

    # ---------- звук
    def audio(self, samples: np.ndarray, start_ts: float, kind: str = "mic", speaker: str | None = None,
              exclude: str | None = None):
        """Шматок звуку (float32 16 кГц). kind: mic - сама людина за комп'ютером; system - звук дзвінка."""
        if db.settings().get("speech") == "off" or samples.size < 1600:
            return
        self.audio_queue.put((samples, start_ts, kind, speaker, exclude))

    def _audio_worker(self):
        while True:
            item = self.audio_queue.get()
            if item is None:
                break
            samples, start_ts, kind, speaker, exclude = item
            try:
                language = db.settings().get("language", "auto")
                for segment in asr.transcribe(samples, offset=start_ts, language=language):
                    echo = self._echo(kind, segment)
                    if echo and kind == "mic":
                        continue  # мікрофон почув колонки: ця репліка вже є зі звуку дзвінка
                    who_id, who = attribute(self.id, segment["start"], segment["end"], kind, speaker, exclude,
                                            self.source)
                    if echo:
                        # луна з мікрофона прийшла першою - віддаємо репліку справжньому мовцю
                        caption_id = echo["id"]
                        db.update_caption(caption_id, who, segment["text"], who_id)
                        echo["kind"] = kind
                    else:
                        caption_id = db.add_caption(self.id, segment["start"], who, segment["text"], segment["end"],
                                                    who_id)
                        self.recent.append({"id": caption_id, "kind": kind, "start": segment["start"],
                                            "end": segment["end"], "words": plain(segment["text"])})
                    bus.publish("caption", session=self.id, id=caption_id, ts=segment["start"], end=segment["end"],
                                speaker=who, participant=who_id, text=segment["text"])
            except Exception as error:  # noqa: BLE001 - мова не повинна валити аналіз облич
                bus.publish("warning", session=self.id, message=f"мова: {error}")
            finally:
                self.audio_queue.task_done()

    def _echo(self, kind: str, segment: dict) -> dict | None:
        """Та сама фраза з іншого джерела звуку в той самий час."""
        words = plain(segment["text"])
        for other in self.recent:
            if other["kind"] == kind or other["end"] < segment["start"] - 2 or other["start"] > segment["end"] + 2:
                continue
            if difflib.SequenceMatcher(None, words, other["words"]).ratio() >= ECHO_SIMILAR:
                return other
        return None

    def close(self, wait_audio: bool = True):
        if wait_audio:
            self.audio_queue.join()
        self.audio_queue.put(None)
        if self.tracker:
            self.tracker.close()
        for analyzer in self.analyzers.values():
            analyzer.close()
        db.commit()


def plain(text: str) -> str:
    return " ".join(re.findall(r"\w+", text.lower()))


def attribute(session_id: str, start: float, end: float, kind: str, speaker: str | None, exclude: str | None,
              source: str) -> tuple:
    """Хто сказав: мікрофон - людина за комп'ютером; звук дзвінка чи файлу - той, чиї губи рухались."""
    names = {p["participant_id"]: p["display_name"] or f"Учасник {p['number'] or '?'}" for p in db.participants(session_id)}
    if kind == "mic":
        if source == "camera" and names:
            only = next(iter(names))
            return only, names[only]
        return None, speaker or "Ви"
    rows = db.query("SELECT participant_id, speaking FROM frames WHERE session_id=? AND ts BETWEEN ? AND ?",
                    (session_id, start - 0.5, end + 0.5))
    counts: dict = {}
    for row in rows:
        if row["speaking"] and row["participant_id"] != exclude:
            counts[row["participant_id"]] = counts.get(row["participant_id"], 0) + 1
    if not counts:
        return None, "хтось"
    best = max(counts, key=counts.get)
    return best, names.get(best, best)


class Sessions:
    def __init__(self):
        self.live: dict = {}
        self.lock = threading.Lock()

    def create(self, source: str, title: str | None = None, meet_id: str = "") -> str:
        emotions = emotions_allowed(source)
        session_id = db.create_session(title or default_title(source), source, emotions, meet_id)
        with self.lock:
            self.live[session_id] = LiveSession(session_id, source, emotions)
        bus.publish("session", session=session_id, status="live")
        return session_id

    def get(self, session_id: str) -> LiveSession | None:
        with self.lock:
            live = self.live.get(session_id)
        if live is None:
            # розширення Meet після перезапуску сервісу шле кадри в ту саму сесію - піднімаємо її
            session = db.session(session_id)
            if session and session.get("status") in (None, "live") and not session.get("ended_at"):
                with self.lock:
                    live = self.live.setdefault(session_id, LiveSession(
                        session_id, session.get("source") or "meet", bool(session.get("emotions", 1))))
        return live

    def stop(self, session_id: str) -> dict:
        with self.lock:
            live = self.live.pop(session_id, None)
        if live:
            live.close()
        session = db.session(session_id)
        if not session:
            return {"error": "сесію не знайдено"}
        last = db.one("SELECT MAX(ts) AS t FROM frames WHERE session_id=?", (session_id,))
        db.update_session(session_id, ended_at=max(time.time() if live else (last["t"] or time.time()),
                                                   session["started_at"]), status="ready")
        bus.publish("session", session=session_id, status="ready")
        from . import avatar
        builds = avatar.schedule(session_id)
        return {"ok": True, "session_id": session_id, "avatars": builds}


sessions = Sessions()


def decode_jpeg(data: bytes) -> np.ndarray | None:
    frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    return None if frame is None else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
