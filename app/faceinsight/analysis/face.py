"""Аналіз одного обличчя: кадр (кроп навколо голови) -> точки, вирази, AU, емоція, поза голови, погляд.

Конкретна модель (MediaPipe FaceLandmarker: 478 точок + 52 вирази ARKit + матриця пози) схована тут;
решта системи бачить лише словник результату. Усе калібрується саме, без участі людини:
- нейтраль обличчя - 20-й перцентиль кожного виразу за останні 300 кадрів (хтось і в спокої «хмурий»);
- центр екрана - медіана напрямку погляду (вебкамера здебільшого над екраном або збоку від нього).
Мовлення не плутаємо з виразом: губи на «п/б/м» змикаються на ~0.1 с, а вираз тримається від 0.5 с,
тому вирази згладжуємо медіаною за 3 кадри (~0.75 с).
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from .. import config
from . import facs

# прототипи емоцій за EMFACS (Ekman, Friesen): емоція = одночасна активність свого набору AU.
# Друге - ключові AU: емоцію ставимо, лише коли є всі вони (насуплені брови з примруженням без
# стиснутих губ - це зосередженість, а не гнів; підняті під час мови брови без розкритих очей - наголос,
# а не здивування).
EMOTION_PROTOTYPES = {
    "радість": (("AU6", "AU12"), ("AU12",)),            # AU6 (cheekSquint) у MediaPipe майже завжди нуль
    "сум": (("AU1", "AU4", "AU15"), ("AU1", "AU15")),
    "здивування": (("AU1", "AU2", "AU5", "AU26"), ("AU1", "AU2", "AU5")),
    "страх": (("AU1", "AU2", "AU4", "AU5", "AU20"), ("AU1", "AU2", "AU4")),
    "гнів": (("AU4", "AU5", "AU7", "AU24"), ("AU4", "AU24")),  # 4+5+7+24; AU23 MediaPipe не дає
    "огида": (("AU9", "AU15"), ("AU9",)),
}
NEUTRAL_LEVEL = 0.12        # нижче - найсильніша емоція вважається нейтраллю
AU_PRESENT = 0.05           # AU «є» в кадрі
EXPRESSION_FRAMES = 3       # медіана виразів за стільки кадрів (~0.75 с при 4 к/с)
SCREEN_HALF_DEG = (22.0, 14.0)  # «в екран»: монітор 48×30 см за 60 см від очей (та сама модель у 3D)
EYE_SCALE_DEG = 30.0        # градусів повороту ока на одиницю eyeLook*
BASELINE_FRAMES = 300
BASELINE_PERCENTILE = 20
BASELINE_MIN = 12           # ~3 с при 4 к/с - доти без поправки на нейтраль
SPEAK_WINDOW = 10           # кадрів, по яких дивимось коливання рота (~2.5 с)
SPEAK_SPREAD = 0.035        # розкид jawOpen, вище якого людина говорить
PROFILE_DEG = 45.0          # далі цього повороту вирази ненадійні - емоцію не стверджуємо
GAZE_HISTORY, GAZE_WARMUP = 300, 30
GAZE_CENTRE_PITCH, GAZE_CENTRE_YAW = (-30.0, 8.0), 30.0

AU_NAMES = {unit.code: unit.name_uk for unit in facs.ACTION_UNITS}


def aus_from_blendshapes(blendshapes: dict) -> dict:
    """Інтенсивність AU = середнє своїх виразів ARKit (словник спільний із конвеєром диплома)."""
    result = {}
    for unit in facs.ACTION_UNITS:
        if unit.arkit:
            values = [blendshapes.get(shape, 0.0) * weight for shape, weight in unit.arkit.items()]
            result[unit.code] = round(float(np.mean(values)), 4)
    return result


def one_sided(blendshapes: dict) -> float:
    """Презирство за EMFACS однобічне (R12A+R14A): різниця лівого й правого кута рота та ямочок.

    Симетрична усмішка - радість. cheekSquint (AU6) у MediaPipe майже завжди нуль, тож за простим
    середнім будь-яка усмішка вигравала б у радості як «презирство»."""
    smile = blendshapes.get("mouthSmileLeft", 0.0) - blendshapes.get("mouthSmileRight", 0.0)
    dimple = blendshapes.get("mouthDimpleLeft", 0.0) - blendshapes.get("mouthDimpleRight", 0.0)
    return abs(smile + dimple) / 2


def emotions_from_aus(aus: dict, blendshapes: dict) -> tuple:
    """(розподіл, переможець, AU, що його дали) - емоція завжди з поясненням.

    Сила емоції = середня інтенсивність її AU, якщо в кадрі є всі ключові AU, інакше 0."""
    scores = {}
    for name, (codes, keys) in EMOTION_PROTOTYPES.items():
        complete = all(aus.get(code, 0.0) > AU_PRESENT for code in keys)
        scores[name] = round(float(np.mean([aus.get(code, 0.0) for code in codes])), 4) if complete else 0.0
    scores["презирство"] = round(float(one_sided(blendshapes)), 4)
    best = max(scores, key=scores.get)
    if scores[best] < NEUTRAL_LEVEL:
        return scores, "нейтральність", []
    if best == "презирство":
        reasons = ["AU12", "AU14"]
    else:
        reasons = sorted(EMOTION_PROTOTYPES[best][0], key=lambda code: -aus.get(code, 0.0))
    return scores, best, [code for code in reasons if aus.get(code, 0.0) > AU_PRESENT][:3]


def head_angles(matrix: np.ndarray) -> dict:
    rotation = matrix[:3, :3]
    yaw = math.degrees(math.atan2(-rotation[2, 0], math.hypot(rotation[0, 0], rotation[1, 0])))
    pitch = math.degrees(math.atan2(rotation[2, 1], rotation[2, 2]))
    roll = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
    return {"yaw": round(yaw, 1), "pitch": round(pitch, 1), "roll": round(roll, 1)}


def eye_angles(blendshapes: dict) -> tuple:
    """Поворот очей відносно голови, градуси (вбік «+» - до лівого боку людини, вгору «+»)."""
    b = blendshapes.get
    eye_yaw = EYE_SCALE_DEG * ((b("eyeLookOutLeft", 0) - b("eyeLookInLeft", 0)
                                + b("eyeLookInRight", 0) - b("eyeLookOutRight", 0)) / 2)
    eye_pitch = EYE_SCALE_DEG * ((b("eyeLookUpLeft", 0) + b("eyeLookUpRight", 0)
                                  - b("eyeLookDownLeft", 0) - b("eyeLookDownRight", 0)) / 2)
    return eye_yaw, eye_pitch


def screen_zone(off_yaw: float, off_pitch: float) -> str:
    across, upward = abs(off_yaw) / SCREEN_HALF_DEG[0], abs(off_pitch) / SCREEN_HALF_DEG[1]
    if across <= 1 and upward <= 1:
        return "екран"
    if across > upward:
        return "ліворуч" if off_yaw > 0 else "праворуч"
    return "вгору" if off_pitch > 0 else "вниз"


class GazeCentre:
    """Де в людини екран: медіана погляду за останні кадри (людина на дзвінку здебільшого дивиться в екран)."""

    def __init__(self):
        self.yaw, self.pitch = deque(maxlen=GAZE_HISTORY), deque(maxlen=GAZE_HISTORY)

    def update(self, yaw: float, pitch: float) -> tuple:
        self.yaw.append(yaw)
        self.pitch.append(pitch)
        if len(self.yaw) < GAZE_WARMUP:
            return 0.0, 0.0
        return (float(np.clip(np.median(self.yaw), -GAZE_CENTRE_YAW, GAZE_CENTRE_YAW)),
                float(np.clip(np.median(self.pitch), *GAZE_CENTRE_PITCH)))


class NeutralBaseline:
    """Спокійне обличчя конкретної людини: відхилення від її власного «нуля», а не від нуля моделі."""

    def __init__(self):
        self.window: deque = deque(maxlen=BASELINE_FRAMES)

    def update(self, blendshapes: dict) -> dict:
        self.window.append(blendshapes)
        if len(self.window) < BASELINE_MIN:
            return dict(blendshapes)
        corrected = {}
        for name, value in blendshapes.items():
            base = float(np.percentile([frame.get(name, 0.0) for frame in self.window], BASELINE_PERCENTILE))
            corrected[name] = round(float(np.clip((value - base) / max(1.0 - base, 1e-6), 0.0, 1.0)), 4)
        return corrected

    @property
    def ready(self) -> bool:
        return len(self.window) >= BASELINE_MIN


def create_landmarker(video: bool = True, num_faces: int = 1):
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    options = vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(config.FACE_MODEL)),
        running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
        num_faces=num_faces, output_face_blendshapes=True, output_facial_transformation_matrixes=True)
    return vision.FaceLandmarker.create_from_options(options)


def to_image(rgb: np.ndarray):
    import mediapipe as mp
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))


class FaceAnalyzer:
    """Аналізатор одного обличчя в часі (у режимі VIDEO мітки часу мають зростати).

    emotions=False - режим без емоцій (співбесіди, робота, навчання): емоції не обчислюються й не
    зберігаються взагалі, лишаються погляд, увага, мовлення."""

    def __init__(self, emotions: bool = True):
        self.landmarker = create_landmarker(video=True)
        self.emotions_on = emotions
        self.last_ms = 0
        self.previous_head = None
        self.baseline = NeutralBaseline()
        self.gaze_centre = GazeCentre()
        self.jaw = deque(maxlen=SPEAK_WINDOW)
        self.expressions: deque = deque(maxlen=EXPRESSION_FRAMES)

    def close(self):
        self.landmarker.close()

    def analyze(self, rgb: np.ndarray, ts_ms: int) -> dict:
        ts_ms = max(int(ts_ms), self.last_ms + 1)
        self.last_ms = ts_ms
        result = self.landmarker.detect_for_video(to_image(rgb), ts_ms)
        if not result.face_blendshapes:
            self.previous_head = None
            self.expressions.clear()  # після зникнення вираз рахуємо з нуля, а не з кадрів до того
            return {"found": False, "emotion": None, "zone": None, "speaking": False}
        raw = {c.category_name: round(float(c.score), 4) for c in result.face_blendshapes[0]}
        points = np.array([[p.x, p.y] for p in result.face_landmarks[0]])
        h, w = rgb.shape[:2]
        box = (float(points[:, 0].min() * w), float(points[:, 1].min() * h),
               float(points[:, 0].max() * w), float(points[:, 1].max() * h))
        head = head_angles(np.array(result.facial_transformation_matrixes[0]))
        self.expressions.append(self.baseline.update(raw))
        corrected = {name: float(np.median([frame.get(name, 0.0) for frame in self.expressions]))
                     for name in self.expressions[-1]}
        aus = aus_from_blendshapes(corrected)
        profile = abs(head["yaw"]) > PROFILE_DEG
        if self.emotions_on:
            scores, emotion, reasons = emotions_from_aus(aus, corrected)
            if profile:  # краще чесне «не видно», ніж вигадана емоція на боковому ракурсі
                emotion, reasons = "профіль", []
        else:
            scores, emotion, reasons = {}, None, []
        # погляд, моргання й мова - з сирих форм: там нуль і так означає спокій
        eye_yaw, eye_pitch = eye_angles(raw)
        yaw, pitch = head["yaw"] + eye_yaw, head["pitch"] + eye_pitch
        centre = self.gaze_centre.update(yaw, pitch)
        zone = screen_zone(yaw - centre[0], pitch - centre[1])
        self.jaw.append(raw.get("jawOpen", 0.0))
        spread = float(np.std(self.jaw)) if len(self.jaw) >= 4 else 0.0
        motion = 0.0
        if self.previous_head is not None:
            motion = math.hypot(head["yaw"] - self.previous_head["yaw"], head["pitch"] - self.previous_head["pitch"])
        self.previous_head = head
        return {
            "found": True,
            "box": box,                                  # рамка обличчя в пікселях кропу
            "emotion": emotion, "emotions": scores, "reasons": reasons,
            "aus": aus if self.emotions_on else {},
            "head": head,
            "gaze": {"yaw": round(yaw, 1), "pitch": round(pitch, 1), "eye_yaw": round(eye_yaw, 1),
                     "eye_pitch": round(eye_pitch, 1), "centre": [round(centre[0], 1), round(centre[1], 1)]},
            "zone": zone,
            "speaking": bool(spread > SPEAK_SPREAD),
            "blink": round(max(raw.get("eyeBlinkLeft", 0), raw.get("eyeBlinkRight", 0)), 3),
            "motion": round(motion, 1),
            "calibrated": self.baseline.ready,
        }
