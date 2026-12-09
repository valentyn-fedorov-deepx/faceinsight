"""Шляхи й налаштування FaceInsight. Усе локальне: дані поруч із програмою, нічого не йде в мережу."""
from __future__ import annotations

import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent              # .../app/faceinsight
ROOT = APP_DIR.parents[1]                               # G:/faceinsight
DATA_DIR = Path(os.environ.get("FACEINSIGHT_DATA", ROOT / "data"))
DB_PATH = DATA_DIR / "faceinsight.db"
SESSIONS_DIR = DATA_DIR / "sessions"                    # кропи облич для 3D (по сесії й учаснику)
UPLOADS_DIR = DATA_DIR / "uploads"                      # відеофайли, які людина дала на аналіз
LOGS_DIR = DATA_DIR / "logs"
MODELS_DIR = APP_DIR / "models"
FACE_MODEL = MODELS_DIR / "face_landmarker.task"
WHISPER_DIR = MODELS_DIR / "whisper"
STATIC_DIR = APP_DIR / "static"                         # зібраний інтерфейс (web/dist)
VIEWER_PAGE = ROOT / "mock" / "viewer.html"             # 3D-переглядач гаусіан (WebGL2)
SCENES_ROOT = Path(os.environ.get("FACEINSIGHT_SCENES", "G:/face_diploma/outputs/hravatar"))

HOST = "127.0.0.1"                                      # лише ця машина
PORT = int(os.environ.get("FACEINSIGHT_PORT", "8750"))

ANALYSIS_FPS = 4.0          # кадрів аналізу на секунду: і для живих джерел, і для файлів
MIN_AVATAR_FRAMES = 60      # менше - 3D-аватар не вийде (~15 с обличчя в кадрі)
IDLE_SHUTDOWN_MIN = 20      # без вікна програми й без роботи сервіс сам закривається

for folder in (DATA_DIR, SESSIONS_DIR, UPLOADS_DIR, LOGS_DIR, WHISPER_DIR):
    folder.mkdir(parents=True, exist_ok=True)
