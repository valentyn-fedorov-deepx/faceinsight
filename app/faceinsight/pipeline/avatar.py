"""3D-аватари: рушій навчання (HRAvatar на CUDA у Linux-підсистемі WSL) і готові 3D-сцени.

Програма працює й без рушія - тоді немає лише НОВИХ аватарів; готові сцени переглядаються завжди.
Рушій - окремий процес у WSL; сюди повертаються лише етапи (з data/avatar_jobs.json) і готова сцена.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

from .. import bus, config
from ..db import db
from .recorder import crop_count, frames_folder, safe_name

CAPTURES = config.DATA_DIR / "captures"
JOBS_FILE = config.DATA_DIR / "avatar_jobs.json"     # етапи, які пише конвеєр у WSL
MAX_AVATARS = 4                                      # на сесію - найбільше представлених людей
NO_WINDOW = 0x08000000                               # CREATE_NO_WINDOW: жодних чорних вікон консолі
STAGES = {                                           # етап конвеєра -> (частка готовності, як сказати людині)
    "у черзі": (0.02, "чекає на GPU"), "конвертація": (0.03, "готую відео"), "збірка": (0.04, "готую кадри"),
    "підготовка": (0.05, "готую кадри й маски"), "відсів": (0.08, "відсіваю кадри без обличчя"),
    "трекінг": (0.12, "відстежую голову (FLAME)"), "навчання": (0.25, "навчаю 3D-модель"),
    "метрики": (0.88, "перевіряю якість"), "3D-сцена": (0.92, "збираю 3D-сцену"), "готово": (1.0, "готово"),
}
TRAIN_MINUTES = 18                                   # типова тривалість навчання - для плавного прогресу

_engine = {"checked": 0.0, "status": None}
_engine_lock = threading.Lock()


def subject_for(session_id: str, participant_id: str) -> str:
    return f"meet_{safe_name(session_id)}_{safe_name(participant_id)}"


def scene_dir(subject: str) -> Path:
    return config.SCENES_ROOT / subject / "scene"


def scene_ready(subject: str) -> bool:
    return (scene_dir(subject) / "scene.json").is_file()


def scene_summary(subject: str) -> dict | None:
    path = scene_dir(subject) / "scene.json"
    if not path.is_file():
        return None
    try:
        scene = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return {"subject": subject, "frames": scene.get("кадрів"), "attention": scene.get("дивився в екран, %"),
            "away": scene.get("відводив погляд, разів"), "gaussians": scene.get("точок")}


# ---------- рушій
def engine_status(force: bool = False) -> dict:
    """Чи може ця машина зараз будувати аватари (WSL + дистрибутив face). Кешується на 2 хвилини."""
    with _engine_lock:
        if not force and _engine["status"] and time.time() - _engine["checked"] < 120:
            return _engine["status"]
        status = _probe()
        _engine.update(checked=time.time(), status=status)
    bus.publish("engine", engine="avatar", **status)
    return status


def _probe() -> dict:
    try:
        listed = subprocess.run(["wsl.exe", "-l", "-q"], capture_output=True, timeout=15, creationflags=NO_WINDOW)
        names = listed.stdout.decode("utf-16-le", "ignore").replace("\x00", "").split()
    except (OSError, subprocess.TimeoutExpired):
        return {"available": False, "reason": "no-wsl", "message": "Linux-підсистема Windows (WSL) не встановлена"}
    if "face" not in names:
        return {"available": False, "reason": "no-distro",
                "message": "не знайдено середовище face з конвеєром 3D (WSL)"}
    try:
        probe = subprocess.run(["wsl.exe", "-d", "face", "-u", "root", "-e", "true"], capture_output=True, timeout=60,
                               creationflags=NO_WINDOW)
    except subprocess.TimeoutExpired:
        return {"available": False, "reason": "timeout", "message": "WSL не відповідає"}
    text = (probe.stdout + probe.stderr).decode("utf-16-le", "ignore").replace("\x00", "")
    if probe.returncode != 0:
        if "HYPERV" in text.upper() or "Virtual Machine Platform" in text:
            return {"available": False, "reason": "hypervisor",
                    "message": "гіпервізор Windows вимкнено - WSL не стартує",
                    "fix": "PowerShell від адміністратора: bcdedit /set hypervisorlaunchtype auto, потім перезавантаження "
                           "(або увімкнути компонент «Платформа віртуальної машини»)"}
        return {"available": False, "reason": "wsl-error", "message": text.strip()[:300] or "WSL повернув помилку"}
    return {"available": True, "reason": "ok", "message": "готовий"}


# ---------- планування
def candidates(session_id: str) -> list:
    """Хто має досить кадрів для аватара (більше кадрів - першим)."""
    people = [(p["participant_id"], crop_count(session_id, p["participant_id"])) for p in db.participants(session_id)]
    people = [(pid, count) for pid, count in people if count >= config.MIN_AVATAR_FRAMES]
    return sorted(people, key=lambda item: -item[1])[:MAX_AVATARS]


def schedule(session_id: str, force: bool = False) -> list:
    """Після сесії: аватар кожному, у кого є з чого (якщо рушій доступний і 3D увімкнено)."""
    if not force and db.settings().get("avatars") == "off":
        return []
    people = candidates(session_id)
    if not people or not engine_status()["available"]:
        return []
    from .jobs import runner
    existing = {job["participant_id"] for job in db.jobs(session_id) if job["kind"] == "avatar"
                and job["status"] in ("queued", "running", "done")}
    started = []
    for participant_id, _ in people:
        if participant_id in existing and not force:
            continue
        if scene_ready(subject_for(session_id, participant_id)) and not force:
            continue
        started.append(runner.submit(session_id, "avatar", participant_id))
    return started


# ---------- збірка
def _wsl_path(path: Path) -> str:
    resolved = str(Path(path).resolve()).replace("\\", "/")
    return f"/mnt/{resolved[0].lower()}{resolved[2:]}"


def _stage(subject: str) -> str | None:
    try:
        return json.loads(JOBS_FILE.read_text(encoding="utf-8")).get(subject, {}).get("стан")
    except (OSError, ValueError):
        return None


def build(job) -> dict:
    session_id, participant_id = job.session_id, job.participant_id
    engine = engine_status(force=True)
    if not engine["available"]:
        return {"status": "failed", "message": f"3D-рушій недоступний: {engine['message']}"}
    folder = frames_folder(session_id, participant_id)
    frames = crop_count(session_id, participant_id)
    if frames < config.MIN_AVATAR_FRAMES:
        return {"status": "failed", "message": f"замало кадрів обличчя ({frames})"}
    subject = subject_for(session_id, participant_id)
    CAPTURES.mkdir(parents=True, exist_ok=True)
    capture = CAPTURES / f"{safe_name(session_id)}_{safe_name(participant_id)}.mp4"
    job.progress(0.02, "готую відео з кадрів")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "4", "-i", str(folder / "%06d.jpg"),
                    "-vf", "scale=512:512", "-r", "25", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
                    str(capture)], check=True, creationflags=NO_WINDOW)
    held = max(8, round(0.06 * frames))
    budget = int(min(16000, max(8000, 72 * (frames - held))))
    command = ("source /opt/miniforge/etc/profile.d/conda.sh && conda activate hravatar && "
               "cd /mnt/g/faceinsight/server && "
               f"python engine_build.py {subject} {_wsl_path(capture)} --fps 4 --test {held} --iters {budget}")
    log = config.LOGS_DIR / f"engine_{subject}.log"
    with log.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(["wsl.exe", "-d", "face", "-u", "root", "-e", "bash", "-lc", command],
                                   stdout=handle, stderr=subprocess.STDOUT, creationflags=NO_WINDOW)
        stage_started, last_stage = time.time(), None
        while process.poll() is None:
            time.sleep(8)
            if job.cancelled:
                subprocess.run(["wsl.exe", "-d", "face", "-u", "root", "-e", "pkill", "-f", f"run_self_video.sh {subject}"],
                               capture_output=True, creationflags=NO_WINDOW)
                process.kill()
                return {"status": "cancelled"}
            stage = _stage(subject) or "у черзі"
            if stage != last_stage:
                stage_started, last_stage = time.time(), stage
            share, label = STAGES.get(stage, (0.1, stage))
            if stage == "навчання":  # навчання - найдовше; рухаємо смугу за часом, а не стрибком
                share = 0.25 + 0.6 * min(1.0, (time.time() - stage_started) / (TRAIN_MINUTES * 60))
            job.progress(share, label, stage=stage)
    if not scene_ready(subject):
        return {"status": "failed", "message": f"3D-сцену не зібрано (деталі: {log.name})"}
    bus.publish("avatar", session=session_id, participant=participant_id, subject=subject, status="ready")
    return {"status": "done", "message": "3D-аватар готовий"}
