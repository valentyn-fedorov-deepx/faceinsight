"""Локальний сервіс FaceInsight: приймає кадри й субтитри від розширення Chrome, віддає аналіз і звіт.

Тільки стандартна бібліотека (http.server + sqlite3) - жодних додаткових залежностей, окрім уже наявних
mediapipe/opencv/numpy. Сервіс слухає ЛИШЕ 127.0.0.1: кадри не залишають машину, у базу лягають самі числа.

Маршрути:
  GET  /health                         - чи живий сервіс і яка модель
  POST /api/session/start              - {meet_id, title, consent_mode, participants[]} -> {session_id}
  POST /api/session/stop               - {session_id} -> підсумок
  POST /api/participant                - {session_id, participant_id, display_name, consent}
  POST /api/frame                      - {session_id, participant_id, ts, image(base64 jpeg)} -> аналіз кадру
  POST /api/caption                    - {session_id, ts, speaker, text}
  GET  /api/sessions                   - список сесій
  GET  /api/live?session_id=...        - агрегати для панелі
  GET  /report/<session_id>            - HTML-звіт зустрічі
Запуск: python faceinsight_server.py [--port 8750]
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import bisect
import tempfile
import threading
import traceback
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, parse_qs, urlparse

import cv2
import numpy as np

import avatar_jobs
import transcribe
from analysis import MODEL, FaceAnalyzer
import report
from report import meeting_page, avatar_page, live_summary
from storage import Storage

AVATAR_OUTPUTS = Path("/mnt/g/face_diploma/outputs/hravatar")
PORT = 8750
storage = Storage()
analyzers: dict = {}
analyzers_lock = threading.Lock()
frame_counter = {"total": 0, "faces": 0, "last_ms": 0.0}


def asr_state() -> str:
    """Чи піднято розпізнавач мови і на чому він рахує - це перше питання, коли реплік немає."""
    model = getattr(transcribe, "_model", None)
    return "не завантажено" if model is None else getattr(model, "device_used", "?")


crop_windows: dict = {}  # учасник -> згладжене вікно кропу (центр і півсторона у пікселях)
CROP_SMOOTH = 0.92  # наскільки вікно тримається за попереднє положення


def face_crop(rgb: np.ndarray, bbox: tuple, size: int = 512, margin: float = 0.85,
              key: str | None = None) -> np.ndarray:
    """Квадрат навколо голови з запасом на волосся, плечі й повороти; завжди size x size.

    Запас свідомо великий: трекер FLAME далі сам шукає обличчя, і якщо зрізати лоб чи підборіддя,
    він губить кадр. Квадрат за межами картинки доповнюємо краєм, щоб не ламати пропорції обличчя.
    З ключем учасника вікно ще й згладжується у часі - інакше воно смикається за кожним рухом голови,
    і для трекера це виглядає як камера, що сама їздить по кімнаті."""
    height, width = rgb.shape[:2]
    if not bbox or len(bbox) != 4:
        side = min(height, width)
        top, left = (height - side) // 2, (width - side) // 2
        return cv2.resize(rgb[top:top + side, left:left + side], (size, size), interpolation=cv2.INTER_AREA)
    x0, y0, x1, y1 = bbox[0] * width, bbox[1] * height, bbox[2] * width, bbox[3] * height
    centre_x, centre_y = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) * (1 + margin) / 2
    centre_y -= half * 0.14  # лендмарки не доходять до маківки, а для аватара волосся потрібне
    if key is not None:
        previous = crop_windows.get(key)
        if previous:
            weight = CROP_SMOOTH
            centre_x = weight * previous[0] + (1 - weight) * centre_x
            centre_y = weight * previous[1] + (1 - weight) * centre_y
            # півсторону тримаємо ще міцніше: розмір кадру не повинен плавати взагалі
            half = max(previous[2], weight * previous[2] + (1 - weight) * half)
        crop_windows[key] = (centre_x, centre_y, half)
    left, top = int(round(centre_x - half)), int(round(centre_y - half))
    side = int(round(half * 2))
    pad = max(0, -left, -top, left + side - width, top + side - height)
    if pad:
        rgb = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        left, top = left + pad, top + pad
    crop = rgb[top:top + side, left:left + side]
    scale = cv2.INTER_AREA if side >= size else cv2.INTER_CUBIC
    return cv2.resize(crop, (size, size), interpolation=scale)


def analyzer_for(key: str, num_faces: int = 1) -> FaceAnalyzer:
    """Аналізатори живуть по учаснику, а не по сесії: завантаження моделі займає кілька секунд,
    і робити це на першому ж кадрі зустрічі означало б втратити початок."""
    with analyzers_lock:
        if key not in analyzers:
            analyzers[key] = FaceAnalyzer(num_faces=num_faces)
        return analyzers[key]


def prewarm():
    started = time.perf_counter()
    analyzer_for("self").analyze(np.zeros((256, 256, 3), np.uint8), 1)
    print(f"модель прогріта за {time.perf_counter() - started:.1f} с", flush=True)


def decode_image(data_url: str) -> np.ndarray | None:
    payload = data_url.split(",", 1)[-1]
    buffer = np.frombuffer(base64.b64decode(payload), np.uint8)
    frame = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    return None if frame is None else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def scene_timeline(subject: str) -> dict:
    """Покадрові час і емоція 3D-сцени + репліки зустрічі, з якої зібрано аватар.

    Кадр сцени k узятий із файлу запису floor(k * 4 / частота_сцени): кадри зустрічі пишуться 4/с,
    а конвеєр міг брати їх з іншою частотою. Файлу запису відповідає абсолютний час - з index.tsv,
    а для старих сесій - з бази (кадри з обличчям ідуть у тому ж порядку, що й файли)."""
    match = re.fullmatch(r"meet_([0-9a-f]{12})_(.+)", subject)
    scene_file = AVATAR_OUTPUTS / avatar_jobs.safe_name(subject) / "scene" / "scene.json"
    if not match or not scene_file.exists():
        return {"error": "для цього аватара немає зустрічі, з якою його звести"}
    session_id, folder_name = match.groups()
    session = storage.session(session_id)
    if not session:
        return {"error": "зустріч не знайдено"}
    scene = json.loads(scene_file.read_text(encoding="utf-8"))
    sources = scene.get("кадр джерела")
    if not sources:
        return {"error": "сцену зібрано старим експортом - перебудуйте її"}

    raw_ids = {avatar_jobs.safe_name(row["participant_id"]): row["participant_id"]
               for row in storage.participants(session_id)}
    participant = raw_ids.get(folder_name)
    rows = [row for row in storage.frames(session_id, participant) if row["emotion"] != "немає обличчя"] \
        if participant else []
    stamps_file = Path(__file__).resolve().parents[1] / "data" / "sessions" / session_id / folder_name / "index.tsv"
    exact = stamps_file.exists()
    if exact:
        stamps = {}
        for line in stamps_file.read_text(encoding="utf-8").splitlines():
            number, _, value = line.partition("\t")
            stamps[int(number)] = float(value)
        times_by_file = [stamps[key] for key in sorted(stamps)]
    else:
        times_by_file = [row["ts"] for row in rows]
    if not times_by_file:
        return {"error": "немає часу кадрів запису"}

    rate = float(scene.get("кадрів на секунду") or avatar_jobs.SESSION_FPS)
    times = []
    for number in sources:
        file_index = int(number * avatar_jobs.SESSION_FPS / rate + 1e-6)
        times.append(times_by_file[min(file_index, len(times_by_file) - 1)])

    # емоція кадру - з найближчого за часом проаналізованого кадру цієї людини
    emotions = []
    stamps_sorted = [row["ts"] for row in rows]
    for moment in times:
        position = bisect.bisect_left(stamps_sorted, moment)
        nearest = min((p for p in (position - 1, position) if 0 <= p < len(rows)),
                      key=lambda p: abs(stamps_sorted[p] - moment), default=None)
        emotion = rows[nearest]["emotion"] if nearest is not None else None
        # перші секунди нейтраль людини ще не відкалібрована, і сира оцінка дає «гнів» на спокійному
        # обличчі; панель у цей час чесно пише «калібрування» - тут так само лишаємо порожньо
        if emotion and not json.loads(rows[nearest]["signals"] or "{}").get("калібровано", True):
            emotion = None
        emotions.append(emotion)

    lines, approximate = [], False
    for row in storage.captions(session_id):
        moment = float(row["ts"] or 0)
        if moment < 1e9:  # стара репліка: час від старту запису звуку ≈ від старту сесії
            moment += session["started_at"]
            approximate = True
        lines.append({"t": round(moment, 2), "хто": row["speaker"] or "?", "текст": row["text"] or ""})
    lines.sort(key=lambda item: item["t"])
    return {"час": [round(t, 3) for t in times], "емоції": emotions, "репліки": lines,
            "точний час кадрів": exact, "репліки наближено": approximate}




class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):  # власний короткий лог нижче, стандартний шумить на кожен кадр
        pass

    # --- службове ---
    def _send(self, code: int, body: bytes, content_type: str = "application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: dict, code: int = 200):
        self._send(code, json.dumps(payload, ensure_ascii=False).encode("utf-8"))

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        return json.loads(self.rfile.read(length) or b"{}")

    def do_OPTIONS(self):
        self._send(204, b"")

    # --- маршрути ---
    def _static(self, base: Path, name: str) -> bool:
        """Віддає файл із теки base (без виходу за її межі). Потрібно для тестової сторінки без Chrome."""
        target = (base / name).resolve()
        if not str(target).startswith(str(base.resolve())) or not target.is_file():
            return False
        types = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                 ".css": "text/css; charset=utf-8", ".mp4": "video/mp4", ".json": "application/json"}
        self._send(200, target.read_bytes(), types.get(target.suffix, "application/octet-stream"))
        return True

    def _export(self, session_id: str, kind: str):
        """Вивантаження сесії: JSON - усе разом, CSV - покадрові числа для таблиць і графіків."""
        session = storage.session(session_id)
        if not session:
            return self._send(404, b"session not found", "text/plain; charset=utf-8")
        frames, captions = storage.frames(session_id), storage.captions(session_id)
        if kind == "json":
            payload = {"сесія": session, "учасники": storage.participants(session_id),
                       "кадри": frames, "репліки": captions}
            body = json.dumps(payload, ensure_ascii=False, indent=1).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Disposition", f'attachment; filename="{session_id}.json"')
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            return self.wfile.write(body)
        lines = ["час,учасник,емоція,зона погляду,говорить,поворот голови,нахил голови,погляд yaw,погляд pitch"]
        for row in frames:
            head, gaze = json.loads(row["head"] or "{}"), json.loads(row["gaze"] or "{}")
            lines.append(",".join(str(value) for value in (
                round(row["ts"] - session["started_at"], 2), row["participant_id"], row["emotion"], row["zone"],
                row["speaking"], head.get("yaw", ""), head.get("pitch", ""), gaze.get("yaw", ""), gaze.get("pitch", ""))))
        body = ("﻿" + "\n".join(lines)).encode("utf-8")  # BOM, щоб Excel не ламав кирилицю
        self.send_response(200)
        self.send_header("Content-Type", "text/csv; charset=utf-8")
        self.send_header("Content-Disposition", f'attachment; filename="{session_id}.csv"')
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        return self.wfile.write(body)

    def _send_ranged(self, target: Path, content_type: str):
        """Файл із підтримкою Range: без неї <video> не перемотується."""
        size = target.stat().st_size
        header = self.headers.get("Range", "")
        start, end = 0, size - 1
        if header.startswith("bytes="):
            first, _, last = header[6:].split(",")[0].partition("-")
            if first:
                start = int(first)
                end = int(last) if last else size - 1
            elif last:  # «останні N байтів»
                start = max(0, size - int(last))
            end = min(end, size - 1)
        length = max(0, end - start + 1)
        with target.open("rb") as handle:
            handle.seek(start)
            body = handle.read(length)
        self.send_response(206 if header else 200)
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        # сцену перебудовують на місці - кешований splats.bin показав би стару голову
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        if header:
            self.send_header("Content-Range", f"bytes {start}-{start + len(body) - 1}/{size}")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        return self.wfile.write(body)

    def do_GET(self):
        try:
            self._get()
        except Exception as error:  # noqa: BLE001
            traceback.print_exc()
            try:
                self._json({"error": f"{type(error).__name__}: {error}"}, 500)
            except Exception:  # noqa: BLE001
                pass

    def _get(self):
        url = urlparse(self.path)
        root = Path(__file__).resolve().parents[1]
        if url.path in ("/mock", "/mock/"):
            return self._static(root / "mock", "mock.html") or self._send(404, b"no mock page", "text/plain")
        if url.path in ("/live", "/live/"):
            return self._static(root / "mock", "live.html") or self._send(404, b"no live page", "text/plain")
        if url.path in ("/demo", "/demo/"):
            return self._static(root / "mock", "demo_call.html") or self._send(404, b"no demo", "text/plain")
        if url.path in ("/viewer", "/viewer/"):
            return self._static(root / "mock", "viewer.html") or self._send(404, b"no viewer", "text/plain")
        if url.path.startswith("/api/timeline/"):
            return self._json(scene_timeline(url.path.rsplit("/", 1)[-1]))
        if url.path.startswith("/scene/"):
            # дані 3D-сцени: точки, покадрові матриці суглобів і зведення. Імʼя файлу береться
            # з білого списку, щоб із субʼєкта не можна було вилізти кудись іще
            parts = url.path[len("/scene/"):].split("/")
            names = {"scene.json": "application/json; charset=utf-8",
                     "splats.bin": "application/octet-stream", "points.bin": "application/octet-stream",
                     "anim.bin": "application/octet-stream", "expr.bin": "application/octet-stream",
                     "video.mp4": "video/mp4"}
            if len(parts) != 2 or parts[1] not in names:
                return self._send(404, b"no scene file", "text/plain")
            target = AVATAR_OUTPUTS / avatar_jobs.safe_name(parts[0]) / "scene" / parts[1]
            if not target.is_file():
                return self._send(404, b"scene not built", "text/plain")
            return self._send_ranged(target, names[parts[1]])
        if url.path in ("/", "/index.html"):
            return self._static(root / "mock", "dashboard.html") or self._send(404, b"no dashboard", "text/plain")
        if url.path == "/api/avatar/jobs":
            return self._json({"jobs": avatar_jobs.jobs()})
        if url.path.startswith("/avatar/"):
            subject = url.path.rsplit("/", 1)[-1]
            return self._send(200, avatar_page(subject).encode("utf-8"), "text/html; charset=utf-8")
        if url.path == "/artifact":
            target = Path(parse_qs(url.query).get("path", [""])[0])
            allowed = str(target).startswith("/mnt/g/face_diploma/outputs/")
            if not allowed or not target.is_file():
                return self._send(404, b"no artifact", "text/plain")
            types = {".mp4": "video/mp4", ".png": "image/png", ".jpg": "image/jpeg"}
            return self._send(200, target.read_bytes(), types.get(target.suffix, "application/octet-stream"))
        if url.path.startswith("/api/export/"):
            name = url.path[len("/api/export/"):]
            session_id, _, kind = name.rpartition(".")
            return self._export(session_id, kind)
        if url.path.startswith("/static/"):
            return self._static(root / "extension", url.path[len("/static/"):]) or self._send(404, b"no file", "text/plain")
        if url.path.startswith("/media/"):
            media = (root / "data" / url.path[len("/media/"):]).resolve()
            if (media.suffix == ".mp4" and str(media).startswith(str((root / "data").resolve()))
                    and media.is_file()):
                return self._send_ranged(media, "video/mp4")
            return self._static(root / "data", url.path[len("/media/"):]) or self._send(404, b"no media", "text/plain")
        if url.path == "/health":
            return self._json({"ok": True, "model": MODEL.name, "мова": asr_state(),
                               "кадрів": frame_counter["total"],
                               "з обличчям": frame_counter["faces"],
                               "мс на кадр": round(frame_counter["last_ms"], 1)})
        if url.path == "/api/sessions":
            return self._json({"sessions": storage.sessions()})
        if url.path == "/api/live":
            session_id = parse_qs(url.query).get("session_id", [""])[0]
            return self._json(live_summary(storage, session_id))
        if url.path.startswith("/report/"):
            # стара адреса звіту: аналітика й аватар тепер на одній сторінці зустрічі
            self.send_response(302)
            self.send_header("Location", "/meeting/" + url.path.rsplit("/", 1)[-1])
            self.end_headers()
            return None
        if url.path.startswith("/meeting/"):
            session_id = url.path.rsplit("/", 1)[-1]
            download = parse_qs(url.query).get("download", ["0"])[0] == "1"
            page = meeting_page(storage, session_id, embed_css=download)
            if page is None:
                return self._send(404, b"session not found", "text/plain; charset=utf-8")
            if not download:
                return self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
            # завантаження: один самодостатній файл, без запитів до сервісу
            body = page.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Disposition",
                             f'attachment; filename="faceinsight-{session_id}.html"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            return self.wfile.write(body)
        return self._send(404, b"not found", "text/plain; charset=utf-8")

    def do_POST(self):
        try:
            self._post()
        except Exception as error:  # noqa: BLE001
            # без цього будь-який виняток рве з'єднання, і клієнт бачить лише «Failed to fetch»
            traceback.print_exc()
            try:
                self._json({"error": f"{type(error).__name__}: {error}"}, 500)
            except Exception:  # noqa: BLE001 - відповідь уже почали віддавати
                pass

    def _post(self):
        path = urlparse(self.path).path
        if path == "/api/audio":  # шматок звуку зустрічі: розпізнаємо локально і пишемо як репліки
            length = int(self.headers.get("Content-Length", 0))
            session_id = self.headers.get("X-Session-Id", "")
            source = self.headers.get("X-Source", "tab")  # tab - інші учасники, mic - сам користувач
            offset = float(self.headers.get("X-Offset", "0"))
            suffix = ".wav" if "wav" in (self.headers.get("Content-Type") or "") else ".webm"
            chunk = Path(tempfile.mkstemp(suffix=suffix)[1])
            chunk.write_bytes(self.rfile.read(length))
            try:
                started = time.perf_counter()
                segments = transcribe.transcribe(chunk, language=self.headers.get("X-Language") or "uk",
                                                 offset=offset)
                own = unquote(self.headers.get("X-Speaker", "")) or "я"
                exclude = unquote(self.headers.get("X-Self", ""))
                for segment in segments:
                    # мікрофон - завжди сам користувач; звук вкладки - хтось інший, і серед інших
                    # беремо того, чиї губи рухались саме в цей проміжок
                    speaker = (own if source == "mic"
                               else transcribe.attribute_speaker(storage, session_id, segment["початок"],
                                                                 segment["кінець"], exclude=exclude))
                    storage.add_caption(session_id, segment["початок"], speaker, segment["текст"])
                if segments:
                    print(f"[мова] {len(segments)} реплік за {time.perf_counter() - started:.1f} с: "
                          f"{segments[0]['текст'][:60]}", flush=True)
                return self._json({"ok": True, "репліки": segments,
                                   "секунд на розпізнавання": round(time.perf_counter() - started, 2)})
            except Exception as error:  # noqa: BLE001 - відповідаємо помилкою, щоб панель її показала
                return self._json({"error": str(error)}, 500)
            finally:
                chunk.unlink(missing_ok=True)

        if path == "/api/capture":  # сире відео з камери для 3D-аватара, не JSON
            length = int(self.headers.get("Content-Length", 0))
            session_id = self.headers.get("X-Session-Id", "capture")
            saved = avatar_jobs.save_capture(session_id, self.rfile.read(length))
            print(f"[3D] запис збережено: {saved} ({saved.stat().st_size / 1e6:.1f} МБ)", flush=True)
            return self._json({"ok": True, "запис": str(saved), "мегабайт": round(saved.stat().st_size / 1e6, 1)})
        try:
            data = self._body()
        except json.JSONDecodeError:
            return self._json({"error": "некоректний JSON"}, 400)

        if path == "/api/avatar/from_session":
            # аватар із кадрів самої зустрічі: ніякого окремого запису камери не потрібно
            session_id, participant = data.get("session_id", ""), data.get("participant_id", "")
            video = avatar_jobs.video_from_session(session_id, participant, float(data.get("fps", 4)))
            if video is None:
                return self._json({"error": "замало записаних кадрів - увімкніть «Писати кадри» під час розмови"}, 400)
            job_id = avatar_jobs.start(f"{session_id}_{participant}", video, float(data.get("dfov", 58)))
            return self._json({"ok": True, "завдання": job_id, "відео": str(video)})

        if path == "/api/replay":
            subject = data.get("субєкт") or data.get("subject", "")
            if not (Path("/root/work/output/hravatar") / subject).is_dir():
                return self._json({"error": "немає такої моделі"}, 404)
            return self._json({"ok": True, "завдання": avatar_jobs.start_replay(subject, int(data.get("frames", 900)))})

        if path == "/api/scene":
            subject = data.get("субєкт") or data.get("subject", "")
            if not (Path("/root/work/output/hravatar") / subject).is_dir():
                return self._json({"error": "немає такої моделі"}, 404)
            return self._json({"ok": True, "завдання": avatar_jobs.start_scene(subject)})

        if path == "/api/avatar/build":
            capture = Path(data.get("запис") or data.get("capture", ""))
            if not capture.is_file():
                return self._json({"error": "немає запису для збірки"}, 400)
            job_id = avatar_jobs.start(data.get("session_id", "x"), capture, float(data.get("dfov", 58)))
            return self._json({"ok": True, "завдання": job_id})

        if path == "/api/session/start":
            session_id = storage.start_session(data.get("meet_id", ""), data.get("title", ""),
                                               data.get("consent_mode", "self"))
            for person in data.get("participants", []):
                storage.set_participant(session_id, person.get("id", ""), person.get("name", ""),
                                        bool(person.get("consent")))
            print(f"[сесія {session_id}] старт, режим згоди: {data.get('consent_mode')}", flush=True)
            return self._json({"session_id": session_id})

        if path == "/api/session/stop":
            session_id = data.get("session_id", "")
            storage.commit()
            storage.stop_session(session_id)
            summary = live_summary(storage, session_id)
            # аватари збирає сервер: він бачить, у кого справді збереглися кадри, а панель - ні
            builds = avatar_jobs.build_session(session_id)
            print(f"[сесія {session_id}] стоп, кадрів: {summary.get('кадрів', 0)}, "
                  f"аватарів у черзі: {len(builds)}", flush=True)
            return self._json({"ok": True, "summary": summary, "report": f"/meeting/{session_id}",
                               "аватари": [{"учасник": who, "завдання": job} for who, job in builds]})

        if path == "/api/log":
            # події з панелі (звук, дозволи) - у файл, щоб збій реальної зустрічі можна було розібрати
            line = (f"{time.strftime('%Y-%m-%d %H:%M:%S')} [{data.get('session_id', '')}] "
                    f"{str(data.get('text', ''))[:500]}")
            print("[панель]", line, flush=True)
            with (Path(__file__).resolve().parents[1] / "data" / "client.log").open("a", encoding="utf-8") as log:
                log.write(line + "\n")
            return self._json({"ok": True})

        if path == "/api/session/avatars":
            # (пере)зібрати аватари вже завершеної зустрічі - той самий шлях, що й при зупинці
            builds = avatar_jobs.build_session(data.get("session_id", ""))
            return self._json({"ok": True, "аватари": [{"учасник": who, "завдання": job} for who, job in builds]})

        if path == "/api/session/delete":
            session_id = data.get("session_id", "")
            storage.delete_session(session_id)
            print(f"[сесія {session_id}] видалено", flush=True)
            return self._json({"ok": True})

        if path == "/api/participant":
            storage.set_participant(data.get("session_id", ""), data.get("participant_id", ""),
                                    data.get("display_name", ""), bool(data.get("consent")))
            return self._json({"ok": True})

        if path == "/api/frame":
            session_id, participant = data.get("session_id", ""), data.get("participant_id", "self")
            rgb = decode_image(data.get("image", ""))
            if rgb is None:
                return self._json({"error": "кадр не декодується"}, 400)
            started = time.perf_counter()
            max_faces = int(data.get("max_faces", 1))
            if max_faces > 1:  # режим «весь екран Meet»: одна картинка, кілька людей
                analyzer = analyzer_for(f"multi{max_faces}", num_faces=max_faces)
                faces = analyzer.analyze_many(rgb, int(data.get("ts", time.time() * 1000)))
                frame_counter["total"] += 1
                frame_counter["faces"] += len(faces)
                frame_counter["last_ms"] = (time.perf_counter() - started) * 1000
                payload = {"faces": [face.as_dict() for face in faces]}
                if session_id:
                    for index, face in enumerate(faces):
                        storage.add_frame(session_id, f"обличчя {index + 1}", data.get("ts", 0) / 1000.0, face.as_dict())
                    storage.commit()
                return self._json(payload)
            result = analyzer_for(participant).analyze(rgb, int(data.get("ts", time.time() * 1000)))
            if data.get("record") and session_id and result.found:
                # кадри зустрічі лягають на диск, щоб із них потім зібрати аватар і відтворити рухи;
                # ім'я файлу - порядковий номер, щоб відео збиралося у правильному порядку.
                # Пишемо не всю плитку, а квадрат навколо голови: решта кадру для аватара марна,
                # а пікселів на обличчі так у 7-8 разів більше.
                folder = (Path(__file__).resolve().parents[1] / "data" / "sessions"
                          / avatar_jobs.safe_name(session_id) / avatar_jobs.safe_name(participant))
                folder.mkdir(parents=True, exist_ok=True)
                index = len(list(folder.glob("*.jpg")))
                cv2.imwrite(str(folder / f"{index:06d}.jpg"),
                            cv2.cvtColor(face_crop(rgb, result.bbox, key=f"{session_id}/{participant}"),
                                         cv2.COLOR_RGB2BGR),
                            [cv2.IMWRITE_JPEG_QUALITY, 94])
                # абсолютний час кадру - щоб 3D-сцену потім прив'язати до реплік і емоцій
                with (folder / "index.tsv").open("a", encoding="utf-8") as stamps:
                    stamps.write(f"{index}\t{data.get('ts', time.time() * 1000) / 1000.0:.3f}\n")
            frame_counter["total"] += 1
            frame_counter["faces"] += int(result.found)
            frame_counter["last_ms"] = (time.perf_counter() - started) * 1000
            payload = result.as_dict()
            if session_id:
                storage.add_frame(session_id, participant, data.get("ts", time.time() * 1000) / 1000.0, payload)
                if frame_counter["total"] % 25 == 0:
                    storage.commit()
            return self._json(payload)

        if path == "/api/caption":
            storage.add_caption(data.get("session_id", ""), data.get("ts", time.time() * 1000) / 1000.0,
                                data.get("speaker", ""), data.get("text", ""))
            return self._json({"ok": True})

        return self._json({"error": "невідомий маршрут"}, 404)


def local_timezone():
    """WSL за замовчуванням живе в UTC, а час у звіті читає людина - беремо її пояс (FACEINSIGHT_TZ,
    інакше Київ), якщо TZ не задано явно. Дочірні збірки успадковують його разом з оточенням."""
    if os.environ.get("TZ") or time.strftime("%z") not in ("+0000", "-0000"):
        return
    os.environ["TZ"] = os.environ.get("FACEINSIGHT_TZ", "Europe/Kyiv")
    time.tzset()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=PORT)
    args = ap.parse_args()
    local_timezone()
    avatar_jobs.resume()  # збірки переживають перезапуск сервісу - повертаємо їх під нагляд
    # завантажений звіт має відкриватись без сервісу, тому стилі вшиваємо у файл
    theme = Path(__file__).resolve().parents[1] / "extension" / "theme.css"
    if theme.exists():
        report.STYLE_TAG = "<style>" + theme.read_text(encoding="utf-8") + "</style>" 
    if not MODEL.exists():
        raise SystemExit(f"немає моделі {MODEL}")
    prewarm()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"FaceInsight слухає http://127.0.0.1:{args.port} (модель {MODEL.name}, база {Path(storage.connection.execute('PRAGMA database_list').fetchone()[2]).name})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        storage.commit()
        print("зупинено")


if __name__ == "__main__":
    main()
