"""Аналіз відеофайлу: той самий конвеєр, що й наживо, але швидше за реальний час і без участі людини.

Кадри - 4 на секунду відео (PyAV, без зовнішнього ffmpeg), обличчя веде FaceTracker; звук -
розпізнавання мови по всьому файлу з прив'язкою реплік до того, чиї губи рухались.
"""
from __future__ import annotations

import cv2

from .. import bus, config
from ..analysis.tracker import FaceTracker
from ..db import db
from ..speech import asr
from .recorder import CropRecorder
from .sessions import attribute, emotions_allowed

MAX_SIDE = 1920     # більші кадри зменшуємо: облич це не погіршує, а час аналізу - так


def ingest(job) -> dict:
    session = db.session(job.session_id)
    path = session["media"]
    origin = session["started_at"]
    emotions = bool(session.get("emotions", 1))
    import av

    tracker = FaceTracker(source="file", emotions=emotions)
    recorders: dict = {}
    known: set = set()
    step = 1.0 / config.ANALYSIS_FPS
    analyzed = 0
    duration = 0.0
    try:
        with av.open(path) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            duration = float(container.duration / 1e6) if container.duration else float(
                (stream.duration or 0) * stream.time_base)
            next_t, last_report = 0.0, 0.0
            for frame in container.decode(stream):
                if job.cancelled:
                    return {"status": "cancelled"}
                if frame.time is None or frame.time + 1e-6 < next_t:
                    continue
                t = float(frame.time)
                next_t = t + step
                rgb = frame.to_ndarray(format="rgb24")
                scale = MAX_SIDE / max(rgb.shape[:2])
                if scale < 1:
                    rgb = cv2.resize(rgb, (int(rgb.shape[1] * scale), int(rgb.shape[0] * scale)), interpolation=cv2.INTER_AREA)
                ts = origin + t
                for result in tracker.process(rgb, int(t * 1000)):
                    key = result["key"]
                    if key not in known:
                        known.add(key)
                        db.set_participant(job.session_id, key, None, result["number"])
                    db.add_frame(job.session_id, key, ts, result)
                    if result["found"]:
                        recorder = recorders.get(key) or recorders.setdefault(key, CropRecorder(job.session_id, key))
                        recorder.add(rgb, result["rect"], ts)
                analyzed += 1
                if analyzed % 20 == 0:
                    db.commit()
                if duration and t - last_report >= max(1.0, duration / 100):
                    last_report = t
                    job.progress(0.75 * t / duration, f"обличчя: {int(t // 60)}:{int(t % 60):02d} з "
                                                     f"{int(duration // 60)}:{int(duration % 60):02d}")
        db.commit()
    finally:
        tracker.close()
    db.update_session(job.session_id, ended_at=origin + duration)

    if db.settings().get("speech") != "off":
        job.progress(0.78, "мова: розпізнавання")
        audio = asr.decode_audio(path)
        if audio.size:
            language = db.settings().get("language", "auto")
            for segment in asr.transcribe(audio, offset=origin, language=language):
                who_id, who = attribute(job.session_id, segment["start"], segment["end"], "system", None, None, "file")
                db.add_caption(job.session_id, segment["start"], who, segment["text"], segment["end"], who_id)
    db.update_session(job.session_id, status="ready")
    bus.publish("session", session=job.session_id, status="ready")
    from . import avatar
    avatar.schedule(job.session_id)
    return {"status": "done", "message": f"проаналізовано {analyzed} кадрів"}


def create_from_upload(filename: str, saved_path, title: str | None = None) -> str:
    """Нова сесія з файлу: створюється одразу, аналіз іде в черзі."""
    from .jobs import runner

    name = title or filename.rsplit(".", 1)[0]
    session_id = db.create_session(name, "file", emotions_allowed("file"))
    db.update_session(session_id, media=str(saved_path), status="processing")
    runner.submit(session_id, "file")
    bus.publish("session", session=session_id, status="processing")
    return session_id

