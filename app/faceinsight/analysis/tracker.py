"""Кілька облич в одному відео: знайти, відстежувати в часі й аналізувати кожне окремо.

Одна схема для всіх джерел - камера, вікно дзвінка (сітка Meet/Zoom/Teams), відеофайл:
1. Пошук облич раз на ~1 с: модель на всьому кадрі + на плитках, що перекриваються (2×2, 3×3).
   Без плиток дрібні обличчя в сітці дзвінка не знаходяться зовсім (3×3 у 1080p: 0 із 9).
2. Між пошуками кожне обличчя веде свій аналізатор на власному кропі - там обличчя велике, тож і
   точки, і вирази точніші, ніж на всьому кадрі.
3. Обличчя, що зникло й з'явилось поруч (відвернувся, закрив рукою, пересів), - та сама людина.
   Перед камерою людина одна, тож там доріжка одна завжди.
4. Рамка не стрибає: різка зміна розміру чи місця за кадр - це хибне «обличчя» (тінь, рука),
   такий кадр вважаємо пропуском, а на наступному пошуку рамку підтягуємо до справжнього обличчя.
"""
from __future__ import annotations

import cv2
import numpy as np

from .face import FaceAnalyzer, create_landmarker, to_image

CROP_CONTEXT = 2.0      # кроп для аналізу = стільки розмірів обличчя (з волоссям, підборіддям)
CROP_SIZE = 320         # до такого розміру приводимо кроп: дрібні обличчя збільшуємо
MAX_MISSES = 6          # кадрів без обличчя, після яких доріжка «засинає» (~1.5 с)
REVIVE_SECONDS = 120    # стільки чекаємо, що людина повернеться
REVIVE_RADIUS = 1.6     # ... не далі стількох розмірів обличчя від місця, де зникла
MAX_RESIZE = 2.5        # ... і не в іншому масштабі (інший план у відео - вже не «повернулась»)
JUMP_SIZE = 1.55        # за кадр рамка не росте/меншає сильніше
JUMP_SHIFT = 1.2        # і не зсувається далі стількох своїх ширин
SCAN_LEVELS = {"camera": (1,), "file": (1, 2), "screen": (1, 2, 3)}


def iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def same_face(a, b) -> bool:
    """Та сама людина: рамки перекриваються або центри близько відносно розміру обличчя."""
    if iou(a, b) > 0.25:
        return True
    ca, cb = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2), ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    size = max(min(a[2] - a[0], b[2] - b[0]), 1.0)
    return float(np.hypot(ca[0] - cb[0], ca[1] - cb[1])) < 0.6 * size


def width(box) -> float:
    return max(box[2] - box[0], 1e-6)


def shift(a, b) -> float:
    """Відстань між центрами рамок у ширинах меншої з них."""
    ca, cb = ((a[0] + a[2]) / 2, (a[1] + a[3]) / 2), ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    return float(np.hypot(ca[0] - cb[0], ca[1] - cb[1])) / min(width(a), width(b))


def resize(a, b) -> float:
    """У скільки разів одна рамка ширша за іншу (>= 1)."""
    return max(width(a), width(b)) / min(width(a), width(b))


def area(box) -> float:
    return width(box) * max(box[3] - box[1], 0.0)


def square_crop(rgb: np.ndarray, box, context: float, size: int):
    """Квадрат навколо рамки обличчя (за межами кадру - чорне поле); повертає кроп і його положення."""
    height, width = rgb.shape[:2]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    half = max(box[2] - box[0], box[3] - box[1]) * context / 2
    left, top, side = int(round(cx - half)), int(round(cy - half)), max(int(round(2 * half)), 8)
    pad = max(0, -left, -top, left + side - width, top + side - height)
    source = rgb
    if pad:
        source = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    crop = source[top + pad:top + pad + side, left + pad:left + pad + side]
    interpolation = cv2.INTER_AREA if side > size else cv2.INTER_LINEAR
    return cv2.resize(crop, (size, size), interpolation=interpolation), (left, top, side)


class Track:
    def __init__(self, number: int, box, emotions: bool):
        self.number = number
        self.key = f"p{number}"
        self.box = box
        self.analyzer = FaceAnalyzer(emotions=emotions)
        self.misses = 0
        self.active = True
        self.last_seen = 0.0


class FaceTracker:
    """Стежить за обличчями одного відеопотоку. process() -> результат по кожній активній людині."""

    def __init__(self, source: str = "camera", emotions: bool = True, max_faces: int = 8, scan_every: float = 1.0):
        self.levels = SCAN_LEVELS.get(source, (1, 2))
        self.emotions = emotions
        self.max_faces = 1 if source == "camera" else max_faces
        self.scan_every = scan_every
        self.detector = create_landmarker(video=False, num_faces=min(max_faces, 6))
        self.tracks: list[Track] = []
        self.last_scan = -1e9

    def close(self):
        self.detector.close()
        for track in self.tracks:
            track.analyzer.close()

    # ---------- пошук облич
    def _detect(self, rgb: np.ndarray) -> list:
        height, width = rgb.shape[:2]
        regions = [(0, 0, width, height)] if 1 in self.levels else []
        for level, size, step in ((2, 0.6, 0.4), (3, 0.45, 0.275)):
            if level not in self.levels:
                continue
            for row in range(level):
                for col in range(level):
                    x0, y0 = int(col * step * width), int(row * step * height)
                    regions.append((x0, y0, min(width, x0 + int(size * width)), min(height, y0 + int(size * height))))
        found = []
        for x0, y0, x1, y1 in regions:
            tile = rgb[y0:y1, x0:x1]
            scale = min(1.0, 960 / max(tile.shape[:2]))
            if scale < 1.0:
                tile = cv2.resize(tile, (int(tile.shape[1] * scale), int(tile.shape[0] * scale)), interpolation=cv2.INTER_AREA)
            result = self.detector.detect(to_image(tile))
            for landmarks in result.face_landmarks or []:
                points = np.array([[p.x, p.y] for p in landmarks])
                box = (x0 + points[:, 0].min() * (x1 - x0), y0 + points[:, 1].min() * (y1 - y0),
                       x0 + points[:, 0].max() * (x1 - x0), y0 + points[:, 1].max() * (y1 - y0))
                if box[2] - box[0] >= 24 and not any(same_face(box, other) for other in found):
                    found.append(box)
        return found

    @staticmethod
    def _wake(track: Track, box):
        track.active, track.misses, track.box = True, 0, box

    def _assign(self, detections: list, now: float):
        if self.max_faces == 1:
            # камера: людина перед нею одна - завжди та сама доріжка (та сама нейтраль і центр екрана)
            if not detections:
                return
            box = max(detections, key=area)
            if not self.tracks:
                self.tracks.append(Track(1, box, self.emotions))
            elif not self.tracks[0].active or self.tracks[0].misses or not same_face(box, self.tracks[0].box):
                self._wake(self.tracks[0], box)
            return
        active = [track for track in self.tracks if track.active]
        for box in sorted(detections, key=area, reverse=True):
            match = next((track for track in active if same_face(box, track.box)), None)
            if match:
                if match.misses:  # аналізатор кропу загубив обличчя, а пошук бачить - підтягуємо рамку
                    match.box = box
                continue
            # доріжка саме загубила обличчя, а воно поруч - людина зсунулась, це вона ж
            lost = [track for track in active if track.misses
                    and shift(box, track.box) < REVIVE_RADIUS and resize(box, track.box) < MAX_RESIZE]
            if lost:
                min(lost, key=lambda t: shift(box, t.box)).box = box
                continue
            # людина повернулась поруч зі своїм місцем - та сама доріжка, якщо це місце ніхто не зайняв
            sleeping = [track for track in self.tracks
                        if not track.active and now - track.last_seen < REVIVE_SECONDS
                        and shift(box, track.box) < REVIVE_RADIUS and resize(box, track.box) < MAX_RESIZE
                        and not any(same_face(track.box, other.box) for other in active)]
            if sleeping:
                track = min(sleeping, key=lambda t: shift(box, t.box))
                self._wake(track, box)
                active.append(track)
                continue
            if len(active) < self.max_faces:
                track = Track(len(self.tracks) + 1, box, self.emotions)
                self.tracks.append(track)
                active.append(track)

    # ---------- кадр
    def process(self, rgb: np.ndarray, ts_ms: int) -> list:
        now = ts_ms / 1000.0
        active = [track for track in self.tracks if track.active]
        if not active or now - self.last_scan >= self.scan_every:
            self.last_scan = now
            self._assign(self._detect(rgb), now)
        height, width = rgb.shape[:2]
        results = []
        for track in [t for t in self.tracks if t.active]:
            crop, (left, top, side) = square_crop(rgb, track.box, CROP_CONTEXT, CROP_SIZE)
            result = track.analyzer.analyze(crop, ts_ms)
            if result["found"]:
                k = side / CROP_SIZE
                bx = result.pop("box")
                box = (left + bx[0] * k, top + bx[1] * k, left + bx[2] * k, top + bx[3] * k)
                if resize(box, track.box) > JUMP_SIZE or shift(box, track.box) > JUMP_SHIFT:
                    result = {"found": False, "emotion": None, "zone": None, "speaking": False}  # стрибок - не те обличчя
            if result["found"]:
                track.box = box
                track.misses, track.last_seen = 0, now
            else:
                track.misses += 1
                if track.misses > MAX_MISSES:
                    track.active = False
            x0, y0, x1, y1 = track.box
            result.update(key=track.key, number=track.number,
                          rect=[round(x0 / width, 4), round(y0 / height, 4), round(x1 / width, 4), round(y1 / height, 4)])
            results.append(result)
        return results
