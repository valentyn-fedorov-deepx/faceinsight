"""Розпізнавання мови локально (faster-whisper): звук не залишає комп'ютер.

На GPU - велика модель large-v3-turbo (українську розпізнає помітно краще за small), без GPU - small.
Модель вантажиться у фоні при першому старті програми; доки її немає, решта аналізу працює.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np

from .. import bus, config

_state = {"state": "off", "device": None, "model": None, "message": ""}
_model = None
_lock = threading.Lock()          # одна модель - одне розпізнавання за раз
_loading = threading.Lock()


def _cuda_dlls():
    """ctranslate2 шукає cuBLAS і cuDNN системним пошуком DLL - показуємо йому пакети nvidia у середовищі."""
    import site
    for base in site.getsitepackages():
        for sub in ("cublas", "cudnn", "cuda_nvrtc"):
            folder = Path(base) / "nvidia" / sub / "bin"
            if folder.is_dir():
                os.add_dll_directory(str(folder))
                os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")


def status() -> dict:
    return dict(_state)


def _set(**fields):
    _state.update(fields)
    bus.publish("engine", engine="speech", **_state)


def load():
    """Завантажує модель (при першому запуску - ще й качає її). Безпечно викликати повторно."""
    global _model
    with _loading:
        if _model is not None:
            return _model
        from faster_whisper import WhisperModel
        try:
            import ctranslate2
            gpu = ctranslate2.get_cuda_device_count() > 0
        except Exception:  # noqa: BLE001
            gpu = False
        name = "large-v3-turbo" if gpu else "small"
        _set(state="loading", model=name, device="cuda" if gpu else "cpu",
             message="перше завантаження моделі мови (~1.6 ГБ), далі - миттєво" if gpu else "завантаження моделі мови")
        try:
            if gpu:
                _cuda_dlls()
                model = WhisperModel(name, device="cuda", compute_type="float16", download_root=str(config.WHISPER_DIR))
                # перевірка, що cuDNN справді підхопився: інакше падіння буде вже на першій репліці
                list(model.transcribe(np.zeros(16000, np.float32), language="uk")[0])
            else:
                model = WhisperModel(name, device="cpu", compute_type="int8", download_root=str(config.WHISPER_DIR))
        except Exception as error:  # noqa: BLE001 - без GPU працює й на процесорі, лише повільніше
            if gpu:
                _set(state="loading", model="small", device="cpu", message=f"GPU недоступна ({error}); беру small на CPU")
                model = WhisperModel("small", device="cpu", compute_type="int8", download_root=str(config.WHISPER_DIR))
            else:
                _set(state="error", message=str(error))
                raise
        _model = model
        _set(state="ready", message="")
        return model


def load_in_background():
    threading.Thread(target=lambda: _safe(load), daemon=True, name="asr-load").start()


def _safe(function):
    try:
        function()
    except Exception as error:  # noqa: BLE001
        _set(state="error", message=str(error))


AUTO_LANGUAGES = ("uk", "en")   # «авто» обирає серед цих: інакше українську часто визначає як російську
# типові «галюцинації» whisper на тиші й шумі - фрази з титрів відео, яких ніхто не казав
HALLUCINATIONS = ("редактор субтитр", "субтитры сделал", "субтитры создавал", "продолжение следует",
                  "дякую за перегляд", "спасибо за просмотр", "thanks for watching", "подписывайтесь",
                  "підписуйтесь на канал", "amara.org")


def _language(model, audio: np.ndarray, language: str | None) -> str:
    if language and language != "auto":
        return language
    try:
        _, _, probabilities = model.detect_language(audio[: 16000 * 30])
        scores = dict(probabilities)
        return max(AUTO_LANGUAGES, key=lambda code: scores.get(code, 0.0))
    except Exception:  # noqa: BLE001 - стара версія faster-whisper: українська як найчастіша
        return "uk"


def transcribe(audio: np.ndarray, offset: float = 0.0, language: str | None = "auto") -> list:
    """audio - float32 моно 16 кГц. Повертає [{start, end, text}] з абсолютним часом (offset у секундах)."""
    model = load()
    if audio.size < 8000 or float(np.sqrt(np.mean(audio ** 2))) < 0.003:  # тиша - нема чого розпізнавати
        return []
    with _lock:
        started = time.perf_counter()
        segments, _ = model.transcribe(audio, language=_language(model, audio, language), vad_filter=True,
                                       beam_size=1, condition_on_previous_text=False)
        result = [{"start": round(offset + s.start, 2), "end": round(offset + s.end, 2), "text": s.text.strip()}
                  for s in segments if s.text.strip() and s.no_speech_prob < 0.6
                  and not any(h in s.text.lower() for h in HALLUCINATIONS)]
    if result:
        print(f"[мова] {len(result)} відрізків за {time.perf_counter() - started:.1f} с", flush=True)
    return result


def decode_audio(path: Path | str) -> np.ndarray:
    """Будь-який контейнер (mp4, webm, wav) -> float32 моно 16 кГц через PyAV, без зовнішнього ffmpeg."""
    import av
    chunks = []
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return np.zeros(0, np.float32)
        resampler = av.AudioResampler(format="flt", layout="mono", rate=16000)
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    return np.concatenate(chunks).astype(np.float32) if chunks else np.zeros(0, np.float32)


def pcm16_to_float(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
