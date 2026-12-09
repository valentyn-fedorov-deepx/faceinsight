"""Збірка 3D-аватара (СФ-3): запис із камери -> конвеєр HRAvatar -> обліт і керована модель у звіті.

Важливо: аватар будується НЕ з плитки Meet (вона пережата до ~640x360 і втрачає шкіру), а з локального
запису камери у 720p. Рецепт навчання - той, що виграв на дипломі: lr гаусіан із README HRAvatar,
але з поверненим lr блендшейпів (щоб модель лишалась керованою) і вільнішими вагами LBS (шия).

Робота довга (швидкий профіль ~15 хвилин на вільній GPU), тому кожне завдання живе окремим
відчепленим процесом, а стан пишеться у JSON - і переживає перезапуск сервісу.
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAPTURES = ROOT / "data" / "captures"
JOBS_FILE = ROOT / "data" / "avatar_jobs.json"
PIPELINE = Path("/mnt/g/face_diploma/pipeline/run_self_video.sh")
OUTPUTS = Path("/mnt/g/face_diploma/outputs/hravatar")
RECIPE = ("--expression_dirs_lr 1e-6 --pose_dirs_lr 1e-6 --shape_dirs_lr 1e-6 "
          "--lbs_weights_lr 1e-3")

_lock = threading.Lock()


def _load() -> dict:
    if JOBS_FILE.exists():
        return json.loads(JOBS_FILE.read_text(encoding="utf-8"))
    return {}


def _save(jobs: dict):
    JOBS_FILE.parent.mkdir(parents=True, exist_ok=True)
    JOBS_FILE.write_text(json.dumps(jobs, ensure_ascii=False, indent=1), encoding="utf-8")


def jobs() -> dict:
    with _lock:
        return _load()


def save_capture(session_id: str, data: bytes, suffix: str = ".webm") -> Path:
    CAPTURES.mkdir(parents=True, exist_ok=True)
    path = CAPTURES / f"{session_id}{suffix}"
    path.write_bytes(data)
    return path


def update(job_id: str, **fields):
    with _lock:
        all_jobs = _load()
        all_jobs.setdefault(job_id, {})
        all_jobs[job_id].update(fields)
        _save(all_jobs)


MIN_FRAMES = 60          # менше - аватар із такого не вийде, і нема чого займати GPU
SESSION_FPS = 4          # з такою частотою розширення пише кадри зустрічі
TEST_SHARE = 0.06        # частка кадрів зустрічі на тест (було фіксовано 60 - до третини короткої зустрічі)
# Бюджет навчання: ~72 проходи на кадр, але в межах. На короткій зустрічі (161 кадр) фіксовані 8000
# ітерацій давали 50 проходів і −1.7 дБ на навчених кадрах; 11 600 повернули їх (+4.3 дБ на всьому
# записі проти старого рецепта, split_lab.py). Для довгих записів більше ітерацій майже нічого не дає
# (диплом: 599 кадрів, 8k -> 26k ітерацій = +0.1 дБ), тож стеля - 16 000.
PASSES_PER_FRAME, ITER_MIN, ITER_MAX = 72, 8000, 16000
_gpu = threading.Semaphore(1)  # одна збірка за раз: паралельні лише заважають одна одній


def _run(job_id: str, subject: str, capture: Path, dfov: float, fps: float | None = None,
         test_num: int | None = None, iter_budget: int | None = None):
    """Конвертація запису в mp4 і повний конвеєр: кадри -> маски -> трекінг -> навчання -> вітрина."""
    log_path = ROOT / "data" / f"avatar_{subject}.log"
    try:
        # запис із камери приходить як webm і його треба перекодувати; відео, зібране з кадрів
        # зустрічі, вже готове - конвертувати його «саме в себе» ffmpeg відмовляється
        mp4 = capture if capture.suffix == ".mp4" else capture.with_suffix(".mp4")
        update(job_id, стан="конвертація", лог=str(log_path))
        if mp4 != capture:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(capture),
                            "-vf", "scale=-2:720", "-r", "30", "-an", "-c:v", "libx264", "-crf", "20",
                            "-pix_fmt", "yuv420p", str(mp4)], check=True)
        if mp4.stat().st_size < 1_000_000:
            update(job_id, стан="помилка", повідомлення=f"конвертоване відео замале: {mp4.stat().st_size} байт")
            return
        update(job_id, стан="у черзі")
        _gpu.acquire()
        try:
            _pipeline(job_id, subject, mp4, dfov, fps, log_path, test_num, iter_budget)
        finally:
            _gpu.release()
    except Exception as error:  # noqa: BLE001 - у лог і в стан завдання, щоб було видно в інтерфейсі
        update(job_id, стан="помилка", повідомлення=str(error))


def _pipeline(job_id: str, subject: str, mp4: Path, dfov: float, fps: float | None, log_path: Path,
              test_num: int | None = None, iter_budget: int | None = None):
    """Сам конвеєр - уже під замком черги."""
    # стара робоча тека могла лишитись від обірваної спроби з недокопійованим відео
    shutil.rmtree(Path("/root/work/self") / subject, ignore_errors=True)
    update(job_id, стан="збірка", відео=str(mp4),
           очікувано="швидкий профіль: ~15 хвилин на вільній GPU")
    # FAST=1: 10 кадрів/с замість 30 і бюджет ітерацій замість фіксованих 15 епох.
    # Між 5-ю і 15-ю епохою на тесті різниця 0.05-0.26 dB (виміряно на 6 моделях), а часу - утричі.
    # Частота: кадри зустрічі - 4/с, і брати з них 10/с означало б 2,5x дублікатів.
    # Для запису камери лишаємо типові 10/с швидкого профілю.
    rate = f"FPS={fps:g} " if fps else ""
    # Тестові кадри - кінець запису, якого модель не бачить. Для зустрічей їх мало має бути: переглядач
    # показує ВСЮ розмову, і хвіст, на якому модель не вчилась, виходив гіршим (див. split_lab.py).
    held = f"TEST_NUM={test_num} " if test_num else ""
    budget = f"ITER_BUDGET={iter_budget} " if iter_budget else ""
    command = (f"source /opt/miniforge/etc/profile.d/conda.sh && conda activate hravatar && "
               f"FAST=1 {rate}{held}{budget}DFOV={dfov} LR_PRESET=custom EXTRA_ARGS='{RECIPE}' "
               f"bash {PIPELINE} {subject} {mp4}")
    # start_new_session: збірка триває хвилини, а сервіс можуть перезапустити - дочірній процес
    # інакше помирає разом із ним (перша ж спроба так обірвалась на копіюванні відео)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(["bash", "-lc", command], stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        update(job_id, pid=process.pid)
        # поки конвеєр іде, показуємо його справжній етап: «підготовка», «трекінг», «навчання»
        # Етапи конвеєр друкує рядками «== <етап> <час>» у цей самий лог - окремого chain-файлу
        # для таких запусків немає, тому читаємо те, що реально пишеться.
        while process.poll() is None:
            time.sleep(20)
            marks = [line[3:].split(" ")[0] for line in
                     log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                     if line.startswith("== ")]
            if marks:
                update(job_id, стан=marks[-1])
        code = process.returncode
    if code != 0:
        update(job_id, стан="помилка", код=code, підказка=f"деталі у {log_path}")
        return
    update(job_id, стан="3D-сцена")
    export_scene(subject)
    update(job_id, стан="готово", завершено=time.time(),
           вітрина=f"/avatar/{subject}", модель=f"/root/work/output/hravatar/{subject}")


def safe_name(value: str) -> str:
    """Ідентифікатор учасника в Meet виглядає як spaces/<id>/devices/<n> - із нього не можна робити шлях."""
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in value)[:80] or "x"


def build_session(session_id: str) -> list:
    """Після зупинки: аватар кожному учаснику, у кого є з чого його зібрати.

    Рішення на сервері, а не в панелі: панель не знає, у кого справді збереглися кадри (той, хто сидів
    без камери, у неї теж є), а сервер бачить теки. Повертає [(учасник, завдання)]."""
    folder = ROOT / "data" / "sessions" / safe_name(session_id)
    started = []
    if not folder.is_dir():
        return started
    candidates = sorted(folder.iterdir(), key=lambda p: -len(list(p.glob("*.jpg"))))
    for participant in candidates:
        if not participant.is_dir() or len(list(participant.glob("*.jpg"))) < MIN_FRAMES:
            continue
        frames = len(list(participant.glob("*.jpg")))
        video = video_from_session(session_id, participant.name, SESSION_FPS)
        if video is not None:
            held = max(8, round(TEST_SHARE * frames))
            budget = int(min(ITER_MAX, max(ITER_MIN, PASSES_PER_FRAME * (frames - held))))
            started.append((participant.name, start(f"{session_id}_{participant.name}", video,
                                                    fps=SESSION_FPS, test_num=held, iter_budget=budget)))
    return started


def video_from_session(session_id: str, participant: str, fps: float = 4.0) -> Path | None:
    """Збирає відео з кадрів, записаних під час самої зустрічі.

    Це інше джерело, ніж окремий запис камери: кадри вже пережаті Meet і менші за роздільністю,
    тож аватар вийде грубішим - зате він побудований саме з тієї розмови, рухи якої потім відтворюємо."""
    folder = ROOT / "data" / "sessions" / safe_name(session_id) / safe_name(participant)
    frames = sorted(folder.glob("*.jpg"))
    if len(frames) < MIN_FRAMES:
        return None
    target = CAPTURES / f"{safe_name(session_id)}_{safe_name(participant)}.mp4"
    CAPTURES.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
                    "-pattern_type", "glob", "-i", str(folder / "*.jpg"),
                    "-vf", "scale=512:512:force_original_aspect_ratio=increase,crop=512:512",
                    "-r", "25", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(target)], check=True)
    return target


def start(session_id: str, capture: Path, dfov: float = 58.0, fps: float | None = None,
          test_num: int | None = None, iter_budget: int | None = None) -> str:
    """Запускає збірку в окремому потоці; повертає ідентифікатор завдання."""
    subject = f"meet_{safe_name(session_id)}"
    job_id = subject
    with _lock:  # нова спроба не повинна тягти за собою повідомлення про стару помилку
        all_jobs = _load()
        all_jobs.pop(job_id, None)
        _save(all_jobs)
    update(job_id, завдання=job_id, субєкт=subject, сесія=session_id, стан="у черзі",
           запис=str(capture), створено=time.time(), частота=fps, тест=test_num, ітерацій=iter_budget)
    threading.Thread(target=_run, args=(job_id, subject, capture, dfov, fps, test_num, iter_budget),
                     daemon=True).start()
    return job_id


def start_replay(subject: str, frames: int = 900) -> str:
    """Відтворення розмови аватаром + траєкторія погляду. Окреме завдання, бо триває хвилини."""
    job_id = f"replay_{subject}"
    update(job_id, завдання=job_id, субєкт=subject, стан="відтворення", створено=time.time())

    def run():
        out = OUTPUTS / subject / "replay.mp4"
        log = ROOT / "data" / f"replay_{subject}.log"
        command = (f"source /opt/miniforge/etc/profile.d/conda.sh && conda activate hravatar && "
                   f"cd {Path(__file__).resolve().parent} && "
                   f"python replay.py --model /root/work/output/hravatar/{subject} --out {out} --frames {frames}")
        with log.open("w", encoding="utf-8") as handle:
            process = subprocess.Popen(["bash", "-lc", command], stdout=handle, stderr=subprocess.STDOUT,
                                       start_new_session=True)
            code = process.wait()
        update(job_id, стан="готово" if code == 0 else "помилка", код=code, відео=str(out))

    threading.Thread(target=run, daemon=True).start()
    return job_id


DONE_MARK = "SELF_VIDEO_DONE"  # цим рядком конвеєр закінчує роботу


def _stage_from_log(log_path: pathlib.Path) -> tuple:
    """(останній етап, чи завершено) з логу конвеєра."""
    if not log_path.exists():
        return None, False
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    marks = [line[3:].split(" ")[0] for line in text.splitlines() if line.startswith("== ")]
    return (marks[-1] if marks else None), DONE_MARK in text


def _alive(pid, subject: str) -> bool:
    """Чи це справді наш конвеєр: самого номера мало - після перезапуску WSL їх видають заново."""
    try:
        os.kill(int(pid), 0)
        command = pathlib.Path(f"/proc/{int(pid)}/cmdline").read_bytes().decode("utf-8", "ignore")
    except (OSError, TypeError, ValueError):
        return False
    return subject in command


def _watch(job_id: str, subject: str, pid, holds_gpu: bool = False):
    """Доглядає за вже запущеним процесом: оновлює етап, а наприкінці - підсумок.

    holds_gpu - цей нагляд тримає чергу: поки процес живий, нові збірки не стартують."""
    log_path = ROOT / "data" / f"avatar_{subject}.log"
    try:
        while _alive(pid, subject):
            time.sleep(20)
            stage, _ = _stage_from_log(log_path)
            if stage:
                update(job_id, стан=stage)
        _finish(job_id, subject, log_path)
    finally:
        if holds_gpu:
            _gpu.release()


def _finish(job_id: str, subject: str, log_path: Path):
    """Підсумок конвеєра, що завершився без нашого нагляду: готово (зі сценою) чи помилка."""
    _, done = _stage_from_log(log_path)
    if not done:
        update(job_id, стан="помилка", підказка=f"процес зник, деталі у {log_path}")
        return
    if not (OUTPUTS / subject / "scene" / "scene.json").exists():
        update(job_id, стан="3D-сцена")
        export_scene(subject)
    update(job_id, стан="готово", завершено=time.time(),
           вітрина=f"/avatar/{subject}", модель=f"/root/work/output/hravatar/{subject}")


def resume():
    """Перечитує незавершені завдання при старті сервісу (спершу живі, потім черга)."""
    pending = [(job_id, job) for job_id, job in jobs().items()
               if job.get("стан") not in ("готово", "помилка") and not job_id.startswith(("replay_", "scene_"))]
    queued = []
    for job_id, job in pending:
        subject = job.get("субєкт") or job_id
        log_path = ROOT / "data" / f"avatar_{subject}.log"
        stage, done = _stage_from_log(log_path)
        if done:
            # конвеєр дорахував, поки сервісу не було; сцену доробляємо у фоні, щоб не гальмувати старт
            threading.Thread(target=_finish, args=(job_id, subject, log_path), daemon=True).start()
        elif _alive(job.get("pid"), subject):
            if stage:
                update(job_id, стан=stage)
            holds = _gpu.acquire(blocking=False)  # живий конвеєр і є поточною збіркою черги
            threading.Thread(target=_watch, args=(job_id, subject, job.get("pid"), holds), daemon=True).start()
        elif job.get("стан") == "у черзі" and job.get("запис") and Path(job["запис"]).exists():
            queued.append(job)
        else:
            update(job_id, стан="помилка", підказка="збірку обірвано - запустіть ще раз")
    for job in queued:  # тепер черга знає про живий конвеєр, і ці дочекаються свого часу
        start(job.get("сесія") or job["завдання"], Path(job["запис"]), fps=job.get("частота"),
              test_num=job.get("тест"), iter_budget=job.get("ітерацій"))


def export_scene(subject: str, frames: int = 0) -> int:
    """Вивантажує навчену модель у 3D-сцену для браузера. Повертає код повернення.

    Робиться одразу після навчання: саме сцену людина відкриває першою, і чекати на неї окремо
    - зайвий крок. Хвилина роботи проти години навчання."""
    out = OUTPUTS / subject / "scene"
    log = ROOT / "data" / f"scene_{subject}.log"
    command = (f"source /opt/miniforge/etc/profile.d/conda.sh && conda activate hravatar && "
               f"cd {Path(__file__).resolve().parent} && "
               f"python export_scene.py --model /root/work/output/hravatar/{subject} "
               f"--out {out} --frames {frames}")
    with log.open("w", encoding="utf-8") as handle:
        return subprocess.Popen(["bash", "-lc", command], stdout=handle, stderr=subprocess.STDOUT,
                                start_new_session=True).wait()


def start_scene(subject: str, frames: int = 0) -> str:
    """Окреме завдання на сцену - для аватарів, навчених до появи переглядача."""
    job_id = f"scene_{subject}"
    update(job_id, завдання=job_id, субєкт=subject, стан="сцена", створено=time.time())

    def run():
        code = export_scene(subject, frames)
        update(job_id, стан="готово" if code == 0 else "помилка", код=code)

    threading.Thread(target=run, daemon=True).start()
    return job_id


def artifacts(subject: str) -> dict:
    """Що вже є для показу: обліт камерою, поворот голови, сітка керування, метрики."""
    base = OUTPUTS / subject
    files = {
        "відтворення розмови з поглядом": base / "replay.mp4",
        "обліт": base / "orbit" / "orbit.mp4",
        "поворот голови": base / "turn" / "turn.mp4",
        "сітка ракурсів": base / "turn" / "turn_grid.png",
        "керування виразом": base / "preview" / "sweep.png",
        "тестові кадри": base / "preview" / "test_frames.png",
        "вітрина": base / "showcase.mp4",
    }
    result = {name: str(path) for name, path in files.items() if path.exists()}
    metrics = base / "results.json"
    if metrics.exists():
        result["метрики"] = json.loads(metrics.read_text(encoding="utf-8"))
    if (base / "scene" / "scene.json").exists():
        result["сцена"] = str(base / "scene" / "scene.json")
    replay_summary = base / "replay.json"
    if replay_summary.exists():
        result["увага"] = json.loads(replay_summary.read_text(encoding="utf-8"))
    return result
