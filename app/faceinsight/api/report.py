"""Звіт сесії для інтерфейсу: одне JSON з усім, що треба сторінці сесії (і експорту)."""
from __future__ import annotations

import bisect
import json
import time

from .. import config
from ..analysis import metrics
from ..db import db
from ..pipeline import avatar
from ..pipeline.recorder import crop_count, frames_folder, safe_name


def _name(participant: dict) -> str:
    return participant.get("display_name") or f"Учасник {participant.get('number') or '?'}"


def session_card(row: dict) -> dict:
    """Коротко - для списку на головній."""
    duration = None
    if row.get("ended_at") and row.get("started_at"):
        duration = max(0.0, row["ended_at"] - row["started_at"])
    elif row.get("last_ts") and row.get("started_at"):
        duration = max(0.0, row["last_ts"] - row["started_at"])
    jobs = [job for job in db.jobs(row["id"]) if job["status"] in ("queued", "running")]
    thumb = None
    for participant in db.participants(row["id"]):
        if (frames_folder(row["id"], participant["participant_id"]) / "000000.jpg").is_file():
            thumb = f"/api/sessions/{row['id']}/people/{safe_name(participant['participant_id'])}/thumb.jpg"
            break
    return {"id": row["id"], "title": row.get("title") or "Сесія", "source": row.get("source") or "meet",
            "status": row.get("status") or ("ready" if row.get("ended_at") else "live"),
            "started_at": row.get("started_at"), "duration": round(duration, 1) if duration else None,
            "people": row.get("people") or 0, "frames": row.get("frames") or 0, "thumb": thumb,
            "busy": [{"kind": job["kind"], "progress": job["progress"], "message": job["message"]} for job in jobs]}


def build(session_id: str) -> dict | None:
    session = db.session(session_id)
    if not session:
        return None
    origin = session["started_at"]
    rows = db.frames(session_id)
    last = rows[-1]["ts"] if rows else origin
    end = session.get("ended_at") or last
    seconds = max(1.0, end - origin)
    emotions_on = bool(session.get("emotions", 1) if session.get("emotions") is not None else 1)
    captions = db.captions(session_id)
    jobs = db.jobs(session_id)
    participants = db.participants(session_id)
    by_person: dict = {}
    for row in rows:
        by_person.setdefault(row["participant_id"], []).append(row)
    known = {p["participant_id"] for p in participants}
    for pid in by_person:  # старі сесії: учасник був лише в кадрах
        if pid not in known:
            participants.append({"participant_id": pid, "display_name": pid, "number": None})
    names = {p["participant_id"]: _name(p) for p in participants}
    resolution = 1.0 if seconds <= 1800 else 2.0
    people = []
    for participant in participants:
        pid = participant["participant_id"]
        person_rows = by_person.get(pid, [])
        if not person_rows:
            continue
        summary = metrics.participant_summary(person_rows, origin, emotions_on)
        subject = avatar.subject_for(session_id, pid)
        avatar_job = next((job for job in reversed(jobs) if job["kind"] == "avatar" and job["participant_id"] == pid), None)
        crops = crop_count(session_id, pid)
        people.append({
            "id": pid, "slug": safe_name(pid), "name": names[pid], "number": participant.get("number"),
            "thumb": f"/api/sessions/{session_id}/people/{safe_name(pid)}/thumb.jpg" if crops else None,
            "summary": summary,
            "timeline": metrics.timeline(person_rows, origin, seconds, resolution),
            "avatar": {
                "subject": subject, "ready": avatar.scene_ready(subject), "scene": avatar.scene_summary(subject),
                "frames": crops, "enough": crops >= config.MIN_AVATAR_FRAMES,
                "job": {k: avatar_job[k] for k in ("id", "status", "progress", "message")} if avatar_job else None,
            },
        })
    people.sort(key=lambda p: (p["number"] is None, p["number"] or 0, -p["summary"].get("frames", 0)))
    transcript = [{"t": round(c["ts"] - origin, 2) if c["ts"] and c["ts"] > 1e9 else round(c["ts"] or 0, 2),
                   "end": round(c["end_ts"] - origin, 2) if c.get("end_ts") else None,
                   "speaker": c.get("speaker") or "?", "participant": c.get("participant_id"), "text": c["text"] or ""}
                  for c in captions]
    return {
        "id": session_id, "title": session.get("title") or "Сесія", "source": session.get("source") or "meet",
        "status": session.get("status") or ("ready" if session.get("ended_at") else "live"),
        "started_at": origin, "duration": round(seconds, 1), "emotions": emotions_on,
        "resolution": resolution,
        "people": people,
        "transcript": transcript,
        "keywords": metrics.keywords(captions),
        "speech": metrics.speech_stats(captions, names),
        "jobs": [{k: job[k] for k in ("id", "kind", "participant_id", "status", "progress", "message")} for job in jobs],
        "media": f"/api/sessions/{session_id}/media" if session.get("media") else None,
        "engine": avatar.engine_status(),
    }


def timeline_for_scene(subject: str) -> dict:
    """Покадрові час і емоція 3D-сцени + репліки зустрічі - для субтитрів і смуг у 3D-переглядачі."""
    import re
    match = re.fullmatch(r"meet_([0-9a-f]{12})_(.+)", subject)
    scene_file = avatar.scene_dir(subject) / "scene.json"
    if not match or not scene_file.exists():
        return {"error": "для цього аватара немає зустрічі"}
    session_id, folder_name = match.groups()
    session = db.session(session_id)
    if not session:
        return {"error": "зустріч не знайдено"}
    scene = json.loads(scene_file.read_text(encoding="utf-8"))
    sources = scene.get("кадр джерела")
    if not sources:
        return {"error": "сцену зібрано старим експортом"}
    raw_ids = {safe_name(p["participant_id"]): p["participant_id"] for p in db.participants(session_id)}
    participant = raw_ids.get(folder_name)
    rows = [r for r in db.frames(session_id, participant) if r["emotion"] != "немає обличчя"] if participant else []
    stamps_file = config.SESSIONS_DIR / session_id / folder_name / "index.tsv"
    if stamps_file.exists():
        stamps = {}
        for line in stamps_file.read_text(encoding="utf-8").splitlines():
            number, _, value = line.partition("\t")
            if number.strip().isdigit():
                stamps[int(number)] = float(value)
        times_by_file = [stamps[key] for key in sorted(stamps)]
    else:
        times_by_file = [r["ts"] for r in rows]
    if not times_by_file:
        return {"error": "немає часу кадрів"}
    rate = float(scene.get("кадрів на секунду") or 4)
    times = [times_by_file[min(int(n * 4 / rate + 1e-6), len(times_by_file) - 1)] for n in sources]
    stamps_sorted = [r["ts"] for r in rows]
    emotions = []
    for moment in times:
        position = bisect.bisect_left(stamps_sorted, moment)
        nearest = min((p for p in (position - 1, position) if 0 <= p < len(rows)),
                      key=lambda p: abs(stamps_sorted[p] - moment), default=None)
        emotion = rows[nearest]["emotion"] if nearest is not None else None
        try:
            calibrated = json.loads(rows[nearest]["signals"] or "{}").get("калібровано", True) if nearest is not None else True
        except ValueError:
            calibrated = True
        emotions.append(emotion if calibrated else None)
    lines = []
    for row in db.captions(session_id):
        moment = float(row["ts"] or 0)
        if moment < 1e9:
            moment += session["started_at"]
        lines.append({"t": round(moment, 2), "хто": row["speaker"] or "?", "текст": row["text"] or ""})
    lines.sort(key=lambda item: item["t"])
    return {"час": [round(t, 3) for t in times], "емоції": emotions, "репліки": lines,
            "точний час кадрів": stamps_file.exists(), "репліки наближено": False, "згенеровано": time.time()}
