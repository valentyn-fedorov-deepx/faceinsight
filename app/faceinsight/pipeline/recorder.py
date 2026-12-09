"""Кропи облич для 3D-аватара: квадрат навколо голови 512×512 на кожен проаналізований кадр.

Вікно кропу згладжене в часі (інакше воно смикається за кожним рухом голови, і для трекера FLAME це
виглядає як камера, що сама їздить по кімнаті) і з великим запасом на волосся та підборіддя.
"""
from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np

from .. import config

CROP_SIZE = 512
MARGIN = 0.85       # запас навколо рамки обличчя
SMOOTH = 0.92       # наскільки вікно тримається за попереднє положення
LIFT = 0.14         # точки обличчя не доходять до маківки - зсуваємо вікно вгору


def safe_name(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in str(value))[:80] or "x"


class CropRecorder:
    def __init__(self, session_id: str, participant_id: str):
        self.folder = config.SESSIONS_DIR / safe_name(session_id) / safe_name(participant_id)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.count = len(list(self.folder.glob("*.jpg")))
        self.window = None
        self.lock = threading.Lock()

    def add(self, rgb: np.ndarray, rect, ts: float):
        """rect - рамка обличчя в частках кадру (x0, y0, x1, y1)."""
        height, width = rgb.shape[:2]
        x0, y0, x1, y1 = rect[0] * width, rect[1] * height, rect[2] * width, rect[3] * height
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half = max(x1 - x0, y1 - y0) * (1 + MARGIN) / 2
        cy -= half * LIFT
        with self.lock:
            if self.window:
                px, py, ph = self.window
                cx, cy = SMOOTH * px + (1 - SMOOTH) * cx, SMOOTH * py + (1 - SMOOTH) * cy
                half = max(ph, SMOOTH * ph + (1 - SMOOTH) * half)   # розмір не повинен плавати
            self.window = (cx, cy, half)
            left, top, side = int(round(cx - half)), int(round(cy - half)), int(round(2 * half))
            pad = max(0, -left, -top, left + side - width, top + side - height)
            source = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0)) if pad else rgb
            crop = source[top + pad:top + pad + side, left + pad:left + pad + side]
            if crop.size == 0:
                return
            crop = cv2.resize(crop, (CROP_SIZE, CROP_SIZE),
                              interpolation=cv2.INTER_AREA if side > CROP_SIZE else cv2.INTER_CUBIC)
            index = self.count
            self.count += 1
        cv2.imwrite(str(self.folder / f"{index:06d}.jpg"), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 94])
        with (self.folder / "index.tsv").open("a", encoding="utf-8") as stamps:
            stamps.write(f"{index}\t{ts:.3f}\n")


def frames_folder(session_id: str, participant_id: str) -> Path:
    return config.SESSIONS_DIR / safe_name(session_id) / safe_name(participant_id)


def crop_count(session_id: str, participant_id: str) -> int:
    folder = frames_folder(session_id, participant_id)
    return len(list(folder.glob("*.jpg"))) if folder.is_dir() else 0
