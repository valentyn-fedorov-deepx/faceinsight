"""HTTP/WebSocket-інтерфейс FaceInsight (лише 127.0.0.1): вікно програми, розширення Meet, 3D-переглядач."""
from __future__ import annotations

import asyncio
import base64
import csv
import io
import json
import os
import shutil
import struct
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import unquote

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, RedirectResponse,
                               Response, StreamingResponse)

from .. import __version__, bus, config
from ..db import db
from ..pipeline import avatar, files
from ..pipeline.jobs import runner
from ..pipeline.recorder import frames_folder, safe_name
from ..pipeline.sessions import decode_jpeg, sessions
from ..speech import asr
from . import report

runner.register("file", files.ingest)
runner.register("avatar", avatar.build)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    runner.resume()
    if db.settings().get("speech") != "off":
        asr.load_in_background()
    threading.Thread(target=avatar.engine_status, daemon=True, name="engine-probe").start()
    threading.Thread(target=_idle_watchdog, daemon=True, name="idle").start()
    yield


app = FastAPI(title="FaceInsight", version=__version__, lifespan=lifespan, docs_url="/api/docs")
# розширення Meet ходить сюди зі сторінки meet.google.com
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def _idle_watchdog():
    """Без вікна програми, живих сесій і задач сервіс сам закривається - утиліта не висить у фоні."""
    while True:
        time.sleep(30)
        if bus.clients() or sessions.live or runner.busy():
            bus.last_client_seen = time.time()
            continue
        if time.time() - bus.last_client_seen > config.IDLE_SHUTDOWN_MIN * 60:
            print("[сервіс] без роботи й без вікна - закриваюсь", flush=True)
            os._exit(0)


# ---------------------------------------------------------------- стан
@app.get("/api/status")
def status():
    usage = sum(f.stat().st_size for f in config.SESSIONS_DIR.rglob("*.jpg")) if config.SESSIONS_DIR.exists() else 0
    return {"version": __version__, "face": {"state": "ready"}, "speech": asr.status(),
            "avatar": avatar.engine_status(), "settings": db.settings(),
            "storage": {"frames_mb": round(usage / 1e6, 1), "data_dir": str(config.DATA_DIR)},
            "live": list(sessions.live)}


@app.get("/api/settings")
def get_settings():
    return db.settings()


@app.put("/api/settings")
async def put_settings(request: Request):
    data = await request.json()
    for key, value in data.items():
        try:
            db.set_setting(key, value)
        except KeyError:
            raise HTTPException(400, f"невідоме налаштування {key}")
    if data.get("speech") == "on":
        asr.load_in_background()
    bus.publish("settings", **db.settings())
    return db.settings()


@app.get("/api/events")
async def events(request: Request):
    """Server-Sent Events: сесії, задачі, репліки - вікно програми оновлюється саме."""
    queue = bus.subscribe()
    bus.last_client_seen = time.time()

    async def stream():
        try:
            yield "retry: 2000\n\n"
            while not await request.is_disconnected():
                try:
                    message = await asyncio.wait_for(queue.get(), timeout=15)
                    yield f"data: {message}\n\n"
                except asyncio.TimeoutError:
                    yield ": ping\n\n"
                bus.last_client_seen = time.time()
        finally:
            bus.unsubscribe(queue)

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})


@app.post("/api/shutdown")
def shutdown():
    threading.Timer(0.5, lambda: os._exit(0)).start()
    return {"ok": True}


# ---------------------------------------------------------------- сесії
@app.get("/api/sessions")
def list_sessions():
    return {"sessions": [report.session_card(row) for row in db.sessions()]}


@app.post("/api/sessions")
async def create_session(request: Request):
    data = await request.json()
    source = data.get("source", "camera")
    if source not in ("camera", "screen"):
        raise HTTPException(400, "джерело: camera або screen")
    session_id = sessions.create(source, data.get("title"))
    return {"id": session_id, "ws": f"/ws/live/{session_id}", "emotions": sessions.live[session_id].emotions}


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str):
    data = report.build(session_id)
    if data is None:
        raise HTTPException(404, "сесію не знайдено")
    return data


@app.patch("/api/sessions/{session_id}")
async def patch_session(session_id: str, request: Request):
    data = await request.json()
    if not db.session(session_id):
        raise HTTPException(404, "сесію не знайдено")
    if "title" in data:
        db.update_session(session_id, title=str(data["title"])[:120])
    for participant_id, name in (data.get("names") or {}).items():
        db.set_participant(session_id, participant_id, str(name)[:60] or None)
    bus.publish("session", session=session_id, status="updated")
    return {"ok": True}


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str):
    session = db.session(session_id)
    if not session:
        raise HTTPException(404, "сесію не знайдено")
    if session_id in sessions.live:
        sessions.stop(session_id)
    for job in db.jobs(session_id):
        if job["status"] in ("queued", "running"):
            runner.cancel(job["id"])
    shutil.rmtree(config.SESSIONS_DIR / safe_name(session_id), ignore_errors=True)
    media = session.get("media")
    if media and Path(media).is_file() and Path(media).resolve().is_relative_to(config.UPLOADS_DIR.resolve()):
        Path(media).unlink(missing_ok=True)
    db.delete_session(session_id)
    bus.publish("session", session=session_id, status="deleted")
    return {"ok": True}


@app.post("/api/sessions/{session_id}/stop")
def stop_session(session_id: str):
    return sessions.stop(session_id)


@app.post("/api/sessions/{session_id}/avatars")
def build_avatars(session_id: str):
    engine = avatar.engine_status(force=True)
    if not engine["available"]:
        return JSONResponse({"error": engine["message"], "engine": engine}, 409)
    return {"jobs": avatar.schedule(session_id, force=True)}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    runner.cancel(job_id)
    return {"ok": True}


@app.get("/api/sessions/{session_id}/people/{participant_id}/thumb.jpg")
def thumb(session_id: str, participant_id: str):
    folder = frames_folder(session_id, participant_id)
    frames = sorted(folder.glob("*.jpg"))
    if not frames:
        raise HTTPException(404)
    # кадр із середини: на першому людина часто ще влаштовується перед камерою
    return FileResponse(frames[len(frames) // 3], media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/sessions/{session_id}/people/{participant_id}/frame")
def frame_at(session_id: str, participant_id: str, t: float = 0.0):
    """Кроп обличчя, найближчий до моменту t (с від початку сесії) - щоб побачити, що було в ту мить."""
    session = db.session(session_id)
    folder = frames_folder(session_id, participant_id)
    index_file = folder / "index.tsv"
    if not session or not index_file.is_file():
        raise HTTPException(404)
    target = session["started_at"] + t
    best, best_gap = None, None
    for line in index_file.read_text(encoding="utf-8").splitlines():
        number, _, stamp = line.partition("\t")
        if not number.strip().isdigit():
            continue
        gap = abs(float(stamp) - target)
        if best_gap is None or gap < best_gap:
            best, best_gap = int(number), gap
    path = folder / f"{best:06d}.jpg" if best is not None else None
    if not path or not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/sessions/{session_id}/media")
def media(session_id: str):
    session = db.session(session_id)
    if not session or not session.get("media") or not Path(session["media"]).is_file():
        raise HTTPException(404)
    return FileResponse(session["media"])


@app.post("/api/uploads")
async def upload(file: UploadFile = File(...), title: str | None = Form(None)):
    suffix = Path(file.filename or "video.mp4").suffix.lower() or ".mp4"
    if suffix not in (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"):
        raise HTTPException(400, "потрібен відеофайл (mp4, mov, mkv, webm, avi)")
    target = config.UPLOADS_DIR / f"{int(time.time())}_{safe_name(Path(file.filename or 'video').stem)}{suffix}"
    with target.open("wb") as handle:
        while chunk := await file.read(4 * 1024 * 1024):
            handle.write(chunk)
    session_id = files.create_from_upload(file.filename or target.name, target, title)
    return {"id": session_id}


@app.get("/api/sessions/{session_id}/export.{kind}")
def export(session_id: str, kind: str):
    data = report.build(session_id)
    if data is None:
        raise HTTPException(404)
    name = f"faceinsight-{safe_name(data['title'])}-{session_id}"
    if kind == "json":
        body = json.dumps(data, ensure_ascii=False, indent=1).encode("utf-8")
        return Response(body, media_type="application/json",
                        headers={"Content-Disposition": f'attachment; filename="{session_id}.json"'})
    if kind == "csv":
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(["participant", "t", "emotion", "zone", "speaking", "head_yaw", "head_pitch", "gaze_yaw",
                         "gaze_pitch", "aus"])
        origin = data["started_at"]
        for row in db.frames(session_id):
            head, gaze = json.loads(row["head"] or "{}"), json.loads(row["gaze"] or "{}")
            writer.writerow([row["participant_id"], round(row["ts"] - origin, 2), row["emotion"], row["zone"],
                             row["speaking"], head.get("yaw"), head.get("pitch"), gaze.get("yaw"), gaze.get("pitch"),
                             row["aus"]])
        return Response(("﻿" + out.getvalue()).encode("utf-8"), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="{session_id}.csv"'})
    raise HTTPException(404, f"формат {kind} не підтримується ({name})")


# ---------------------------------------------------------------- живий потік
FRAME, AUDIO = 1, 2


@app.websocket("/ws/live/{session_id}")
async def live(socket: WebSocket, session_id: str):
    """Кадри (JPEG) і звук (PCM16 16 кГц) з вікна програми; у відповідь - результат по кожному обличчю.

    Двійкове повідомлення: [тип u8][вид u8][2 байти резерв][час float64 LE, с епохи][дані]."""
    await socket.accept()
    session = sessions.get(session_id)
    if session is None:
        await socket.close(code=4404)
        return
    counters: dict = {}
    busy = False
    try:
        while True:
            message = await socket.receive()
            if message.get("type") == "websocket.disconnect":
                break
            data = message.get("bytes")
            if not data:
                continue
            kind, sub = data[0], data[1]
            ts = struct.unpack("<d", data[4:12])[0]
            payload = data[12:]
            bus.last_client_seen = time.time()
            if kind == AUDIO:
                session.audio(asr.pcm16_to_float(payload), ts, "mic" if sub == 0 else "system")
                continue
            if kind != FRAME or busy:  # не встигаємо - пропускаємо кадр, а не накопичуємо затримку
                continue
            busy = True
            rgb = await asyncio.to_thread(decode_jpeg, payload)
            if rgb is None:
                busy = False
                continue
            results = await asyncio.to_thread(session.frame, rgb, ts)
            busy = False
            names = {p["participant_id"]: p["display_name"] for p in db.participants(session_id)}
            faces = []
            for r in results:
                c = counters.setdefault(r["key"], {"frames": 0, "visible": 0, "screen": 0, "talk": 0})
                c["frames"] += 1
                if r["found"]:
                    c["visible"] += 1
                    c["screen"] += r.get("zone") == "екран"
                    c["talk"] += bool(r.get("speaking"))
                faces.append({
                    "key": r["key"], "number": r["number"], "name": names.get(r["key"]) or f"Учасник {r['number']}",
                    "found": r["found"], "rect": r["rect"], "zone": r.get("zone"), "emotion": r.get("emotion"),
                    "reasons": r.get("reasons") or [], "speaking": r.get("speaking", False),
                    "calibrated": r.get("calibrated", False), "head": r.get("head"),
                    "attention": round(100 * c["screen"] / max(c["visible"], 1)),
                    "talk": round(100 * c["talk"] / max(c["visible"], 1)),
                })
            await socket.send_text(json.dumps({"type": "frame", "ts": ts, "faces": faces}, ensure_ascii=False))
    except WebSocketDisconnect:
        pass


# ---------------------------------------------------------------- 3D
SCENE_FILES = {"scene.json": "application/json", "splats.bin": "application/octet-stream",
               "points.bin": "application/octet-stream", "anim.bin": "application/octet-stream",
               "expr.bin": "application/octet-stream", "video.mp4": "video/mp4"}


@app.get("/scene/{subject}/{name}")
def scene_file(subject: str, name: str):
    if name not in SCENE_FILES:
        raise HTTPException(404)
    target = avatar.scene_dir(safe_name(subject)) / name
    if not target.is_file():
        raise HTTPException(404, "сцену ще не зібрано")
    return FileResponse(target, media_type=SCENE_FILES[name], headers={"Cache-Control": "no-store"})


@app.get("/api/timeline/{subject}")
def scene_timeline(subject: str):
    return report.timeline_for_scene(subject)


@app.get("/api/avatars")
def list_avatars():
    """Усі готові 3D-аватари (і з цієї версії, і зібрані раніше) - для галереї."""
    items = []
    if config.SCENES_ROOT.is_dir():
        for folder in config.SCENES_ROOT.iterdir():
            summary = avatar.scene_summary(folder.name)
            if not summary:
                continue
            session_id = folder.name[5:17] if folder.name.startswith("meet_") else None
            session = db.session(session_id) if session_id else None
            names = {safe_name(p["participant_id"]): p for p in db.participants(session_id)} if session else {}
            participant = names.get(folder.name[18:]) if session else None
            items.append({**summary, "session": session_id if session else None,
                          "title": session["title"] if session else folder.name,
                          "name": (participant or {}).get("display_name") or (
                              f"Учасник {participant['number']}" if participant and participant.get("number") else None),
                          "updated": (folder / "scene" / "scene.json").stat().st_mtime})
    return {"avatars": sorted(items, key=lambda item: -item["updated"])}


@app.get("/viewer")
def viewer():
    return FileResponse(config.VIEWER_PAGE, media_type="text/html", headers={"Cache-Control": "no-store"})


# ---------------------------------------------------------------- розширення Google Meet (сумісність)
def _legacy_result(result: dict) -> dict:
    gaze = dict(result.get("gaze") or {})
    gaze["zone"] = result.get("zone")
    gaze["центр"] = gaze.pop("centre", [0, 0])
    return {"found": result.get("found", False), "emotion": result.get("emotion"),
            "emotions": result.get("emotions") or {}, "head": result.get("head") or {}, "gaze": gaze,
            "signals": {"говорить": bool(result.get("speaking")), "калібровано": result.get("calibrated", False)}}


@app.get("/health")
def health():
    return {"ok": True, "model": config.FACE_MODEL.name, "мова": asr.status().get("state")}


@app.post("/api/session/start")
async def meet_start(request: Request):
    data = await request.json()
    title = data.get("title") or f"Google Meet · {time.strftime('%d.%m %H:%M')}"
    session_id = sessions.create("meet", title, meet_id=data.get("meet_id", ""))
    return {"session_id": session_id}


@app.post("/api/session/stop")
async def meet_stop(request: Request):
    data = await request.json()
    session_id = data.get("session_id", "")
    result = sessions.stop(session_id)
    return {"ok": True, "summary": {"session_id": session_id}, "report": f"/#/s/{session_id}",
            "аватари": [{"учасник": None, "завдання": job} for job in result.get("avatars", [])]}


@app.post("/api/participant")
async def meet_participant(request: Request):
    data = await request.json()
    sessions.get(data.get("session_id", ""))
    db.set_participant(data.get("session_id", ""), data.get("participant_id", ""), data.get("display_name") or None)
    return {"ok": True}


@app.post("/api/frame")
async def meet_frame(request: Request):
    data = await request.json()
    session = sessions.get(data.get("session_id", ""))
    if session is None:
        return JSONResponse({"error": "сесію не знайдено"}, 404)
    payload = data.get("image", "").split(",", 1)[-1]
    rgb = await asyncio.to_thread(decode_jpeg, base64.b64decode(payload))
    if rgb is None:
        return JSONResponse({"error": "кадр не декодується"}, 400)
    ts = float(data.get("ts", time.time() * 1000)) / 1000.0
    result = await asyncio.to_thread(session.tile, data.get("participant_id", "self"), data.get("name"), rgb, ts,
                                     bool(data.get("record", True)))
    return _legacy_result(result)


@app.post("/api/audio")
async def meet_audio(request: Request):
    session = sessions.get(request.headers.get("X-Session-Id", ""))
    if session is None:
        return JSONResponse({"error": "сесію не знайдено"}, 404)
    body = await request.body()
    offset = float(request.headers.get("X-Offset", "0"))
    source = request.headers.get("X-Source", "tab")
    if (request.headers.get("Content-Type") or "").startswith("audio/wav"):
        samples = asr.pcm16_to_float(body[44:])  # 16 кГц моно PCM16 з заголовком RIFF
    else:
        temp = config.DATA_DIR / f"chunk_{time.time_ns()}.webm"
        temp.write_bytes(body)
        try:
            samples = await asyncio.to_thread(asr.decode_audio, temp)
        finally:
            temp.unlink(missing_ok=True)
    session.audio(samples, offset, "mic" if source == "mic" else "system",
                  unquote(request.headers.get("X-Speaker", "")) or None, unquote(request.headers.get("X-Self", "")) or None)
    return {"ok": True}


@app.post("/api/caption")
async def meet_caption(request: Request):
    data = await request.json()
    db.add_caption(data.get("session_id", ""), float(data.get("ts", time.time() * 1000)) / 1000.0,
                   data.get("speaker", ""), data.get("text", ""))
    return {"ok": True}


@app.get("/api/live")
def meet_live(session_id: str = ""):
    captions = db.captions(session_id)
    from ..analysis import metrics
    return {"session_id": session_id, "теми": [{"слово": k["word"], "разів": k["count"]} for k in metrics.keywords(captions)],
            "останні репліки": [{"speaker": c["speaker"], "text": c["text"]} for c in captions[-5:]]}


@app.post("/api/log")
async def meet_log(request: Request):
    data = await request.json()
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{data.get('session_id', '')}] {str(data.get('text', ''))[:500]}"
    with (config.LOGS_DIR / "client.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
    return {"ok": True}


@app.get("/api/avatar/jobs")
def meet_avatar_jobs():
    jobs = {}
    for job in db.jobs():
        if job["kind"] == "avatar":
            state = {"done": "готово", "failed": "помилка", "cancelled": "помилка"}.get(job["status"], job["message"] or "у черзі")
            jobs[job["id"]] = {"стан": state}
    return {"jobs": jobs}


@app.get("/meeting/{session_id}")
def meeting_redirect(session_id: str):
    return RedirectResponse(f"/#/s/{session_id}")


@app.get("/static/{name:path}")
def extension_static(name: str):
    """Файли панелі розширення - для сторінки-демо дзвінка без розширення."""
    target = (config.ROOT / "extension" / name).resolve()
    if not target.is_relative_to((config.ROOT / "extension").resolve()) or not target.is_file():
        raise HTTPException(404)
    return FileResponse(target)


@app.get("/media/{name:path}")
def data_media(name: str):
    target = (config.DATA_DIR / name).resolve()
    if not target.is_relative_to(config.DATA_DIR.resolve()) or not target.is_file() or target.suffix != ".mp4":
        raise HTTPException(404)
    return FileResponse(target, media_type="video/mp4")


@app.get("/demo")
def demo_call():
    return FileResponse(config.ROOT / "mock" / "demo_call.html", media_type="text/html")


# ---------------------------------------------------------------- інтерфейс програми (зібраний web/)
@app.get("/{path:path}")
def spa(path: str):
    target = (config.STATIC_DIR / path).resolve()
    if path and target.is_relative_to(config.STATIC_DIR.resolve()) and target.is_file():
        cache = "max-age=31536000, immutable" if "/assets/" in target.as_posix() else "no-store"
        return FileResponse(target, headers={"Cache-Control": cache})
    index = config.STATIC_DIR / "index.html"
    if index.is_file():
        return FileResponse(index, media_type="text/html", headers={"Cache-Control": "no-store"})
    return PlainTextResponse("інтерфейс ще не зібрано (web/ -> npm run build)", 503)
