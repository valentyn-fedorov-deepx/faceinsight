"""Розпізнавання мови локально (faster-whisper) і прив'язка реплік до того, хто їх сказав.

Навіщо своє, якщо в Meet є субтитри: субтитри треба вмикати вручну, вони зникають після зустрічі,
дають лише те, що розпізнав Google, і не працюють, якщо зустріч не в Meet. Тут аудіо не залишає машину.

Хто говорить - визначаємо не за голосом, а за губами: у базі вже є покадровий прапорець «говорить»
по кожному учаснику (коливання jawOpen), тож для кожного відрізка тексту беремо того, хто в цей час
найбільше рухав ротом. Для мікрофона джерело відоме без здогадок - це сам користувач.

Перший виклик моделі прогріває CUDA і триває кілька секунд; далі ~25x швидше за реальний час.
"""
from __future__ import annotations

import ctypes
import glob
import site
import subprocess
import tempfile
import threading
from pathlib import Path

MODEL_SIZE = "small"
_model = None
_lock = threading.Lock()


def _preload_cudnn():
    """ctranslate2 шукає cuDNN через dlopen, а він лежить у пакеті torch - підвантажуємо явно.

    Міняти LD_LIBRARY_PATH з Python пізно: лінкер уже ініціалізований на старті процесу."""
    for base in site.getsitepackages():
        for pattern in ("nvidia/cudnn/lib/libcudnn*.so.9", "nvidia/cublas/lib/libcublas*.so.12"):
            for path in sorted(glob.glob(str(Path(base) / pattern))):
                try:
                    ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    pass


def model():
    global _model
    with _lock:
        if _model is None:
            from faster_whisper import WhisperModel
            try:
                _preload_cudnn()
                _model = WhisperModel(MODEL_SIZE, device="cuda", compute_type="float16")
                _model.device_used = "cuda"
            except Exception:  # noqa: BLE001 - на процесорі теж працює, просто повільніше за реальний час
                _model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")
                _model.device_used = "cpu"
        return _model


def to_wav(source: Path) -> Path:
    """Будь-який контейнер від браузера -> 16 кГц моно, як того хоче whisper."""
    target = Path(tempfile.mkstemp(suffix=".wav")[1])
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(source),
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(target)], check=True)
    return target


def transcribe(audio: Path, language: str | None = "uk", offset: float = 0.0) -> list:
    """Повертає відрізки [{початок, кінець, текст}] з абсолютним часом (offset - час початку шматка)."""
    # розширення шле вже готовий wav 16 кГц моно - перекодовувати нічого
    wav = audio if audio.suffix == ".wav" else to_wav(audio)
    try:
        segments, _ = model().transcribe(str(wav), language=language, vad_filter=True, beam_size=1)
        return [{"початок": round(offset + segment.start, 2), "кінець": round(offset + segment.end, 2),
                 "текст": segment.text.strip()}
                for segment in segments if segment.text.strip()]
    finally:
        if wav != audio:
            wav.unlink(missing_ok=True)


def attribute_speaker(storage, session_id: str, start: float, end: float, default: str = "хтось",
                      exclude: str = "") -> str:
    """Хто говорив у цей проміжок: учасник, у якого найбільше кадрів із рухом рота.

    Це дешевий і чесний спосіб без діаризації за голосом: ми й так щокадру знаємо, чий рот рухався."""
    rows = [row for row in storage.frames(session_id) if start - 0.5 <= row["ts"] <= end + 0.5]
    if not rows:
        return default
    counts: dict = {}
    for row in rows:
        if row["speaking"] and row["participant_id"] != exclude:
            counts[row["participant_id"]] = counts.get(row["participant_id"], 0) + 1
    if not counts:
        return default
    best = max(counts, key=counts.get)
    names = {row["participant_id"]: row["display_name"] for row in storage.participants(session_id)}
    return names.get(best) or best
