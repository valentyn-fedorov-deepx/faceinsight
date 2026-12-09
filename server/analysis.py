"""Ядро аналізу обличчя FaceInsight: кадр -> точки, blendshapes, AU, емоції, напрямок погляду.

Реалізує порт IFaceTracker + IEmotionEstimator з ЛР4: конкретна модель (MediaPipe FaceLandmarker) схована
за цим модулем, решта системи працює лише з результатом FaceFrame.
Словник AU <-> blendshapes спільний із конвеєром диплома (`face_diploma/pipeline/facs.py`), щоб аналіз і
керування аватаром говорили однією мовою.

Самоперевірка: python analysis.py <шлях до кадру.png>
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FACS_PATH = Path("/mnt/g/face_diploma/pipeline")
if str(FACS_PATH) not in sys.path:
    sys.path.insert(0, str(FACS_PATH))
import facs  # noqa: E402

MODEL = Path("/mnt/g/face_diploma/external/HRAvatar/assets/smirk/face_landmarker.task")

# прототипи емоцій за EMFACS (Ekman, Friesen): емоція = одночасна активність свого набору AU
EMOTION_PROTOTYPES = {
    "радість": ("AU6", "AU12"),
    "сум": ("AU1", "AU4", "AU15"),
    "здивування": ("AU1", "AU2", "AU5", "AU26"),
    "страх": ("AU1", "AU2", "AU4", "AU5", "AU20"),
    "гнів": ("AU4", "AU5", "AU7", "AU23"),
    "огида": ("AU9", "AU15"),
    "презирство": ("AU12", "AU14"),  # однобічні - див. one_sided(); середнє лишається, якщо форм немає
}
NEUTRAL_LEVEL = 0.12  # нижче цього рівня найсильніша емоція вважається нейтраллю
# Екран - кутовий прямокутник від центру погляду людини: монітор 48×30 см за 60 см від очей.
# Та сама модель у 3D-сцені (export_scene.py), щоб «в екран» у панелі й у 3D означало одне й те саме.
SCREEN_HALF_DEG = (22.0, 14.0)  # півширина, піввисота
EYE_SCALE_DEG = 30.0  # градусів повороту ока на одиницю eyeLook* (на крайніх поглядах форми ~0.8-0.9)
BASELINE_FRAMES = 300  # вікно, по якому оцінюємо спокійне обличчя людини
BASELINE_PERCENTILE = 20  # «спокій» = 20-й перцентиль кожної форми у вікні
BASELINE_MIN = 12  # доки кадрів менше, працюємо без калібрування (при 4 к/с це ~3 секунди)
SPEAK_WINDOW = 10  # кадрів, по яких дивимось коливання рота (при 4-5 к/с це 2 секунди)
SPEAK_SPREAD = 0.035  # розкид jawOpen у вікні, вище якого вважаємо, що людина говорить
SLOT_RADIUS = 0.15  # у межах якої частки кадру вважаємо, що це та сама людина
PROFILE_DEG = 45.0  # далі цього повороту голови blendshapes стають ненадійними, емоцію не стверджуємо


@dataclass
class FaceFrame:
    """Один проаналізований кадр одного учасника."""
    found: bool
    blendshapes: dict = field(default_factory=dict)
    aus: dict = field(default_factory=dict)
    emotions: dict = field(default_factory=dict)
    emotion: str = "немає обличчя"
    head: dict = field(default_factory=dict)       # yaw/pitch/roll, градуси
    gaze: dict = field(default_factory=dict)       # yaw/pitch погляду і зона екрана
    signals: dict = field(default_factory=dict)    # моргання, мовлення, рух голови
    bbox: tuple = ()                               # рамка обличчя у частках кадру (x0, y0, x1, y1)

    def as_dict(self) -> dict:
        return {"found": self.found, "blendshapes": self.blendshapes, "aus": self.aus, "emotions": self.emotions,
                "emotion": self.emotion, "head": self.head, "gaze": self.gaze, "signals": self.signals}


def aus_from_blendshapes(blendshapes: dict) -> dict:
    """Зворотний бік facs.arkit_from_aus: інтенсивність AU = середнє своїх blendshapes."""
    result = {}
    for unit in facs.ACTION_UNITS:
        if not unit.arkit:
            continue
        values = [blendshapes.get(shape, 0.0) * weight for shape, weight in unit.arkit.items()]
        result[unit.code] = round(float(np.mean(values)), 4) if values else 0.0
    return result


def one_sided(blendshapes: dict) -> float:
    """Наскільки кут рота й ямочка працюють з одного боку - саме це за EMFACS і є презирство (R12A+R14A).

    Різниця лівого й правого боку, а не сума: симетрична усмішка - радість. Ямочка й кут рота мають тягнути
    в один бік, тому різниці додаються до модуля, і протилежні асиметрії гасять одна одну."""
    smile = blendshapes.get("mouthSmileLeft", 0.0) - blendshapes.get("mouthSmileRight", 0.0)
    dimple = blendshapes.get("mouthDimpleLeft", 0.0) - blendshapes.get("mouthDimpleRight", 0.0)
    return abs(smile + dimple) / 2


def emotions_from_aus(aus: dict, blendshapes: dict | None = None) -> tuple:
    """Оцінка кожного прототипу = середня інтенсивність його AU; повертає розподіл і назву переможця.

    Презирство рахуємо з асиметрії форм (якщо вони є): двобічні AU12+AU14 - це просто усмішка, а
    cheekSquint (AU6) у MediaPipe майже завжди нуль, тож за старим середнім будь-яка усмішка
    вигравала в радості як «презирство»."""
    scores = {}
    for name, codes in EMOTION_PROTOTYPES.items():
        present = [aus.get(code, 0.0) for code in codes]
        scores[name] = round(float(np.mean(present)), 4) if present else 0.0
    if blendshapes is not None:
        scores["презирство"] = round(float(one_sided(blendshapes)), 4)
    best = max(scores, key=scores.get)
    if scores[best] < NEUTRAL_LEVEL:
        return scores, "нейтральність"
    return scores, best


def head_angles(matrix: np.ndarray) -> dict:
    """Кути голови з матриці перетворення MediaPipe (права система координат камери)."""
    rotation = matrix[:3, :3]
    yaw = math.degrees(math.atan2(-rotation[2, 0], math.hypot(rotation[0, 0], rotation[1, 0])))
    pitch = math.degrees(math.atan2(rotation[2, 1], rotation[2, 2]))
    roll = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
    return {"yaw": round(yaw, 1), "pitch": round(pitch, 1), "roll": round(roll, 1)}


GAZE_HISTORY = 300                      # кадрів, за якими шукаємо «де в людини екран»
GAZE_WARMUP = 30                        # до цього - зона відносно камери, як раніше
# де може бути центр екрана, градусів від камери: по вертикалі від 30° нижче до 8° вище, убік ±30° -
# Meet часто відкритий на моніторі збоку від вебкамери (Valentyn: медіана погляду +20..+24° убік)
GAZE_CENTRE_PITCH = (-30.0, 8.0)
GAZE_CENTRE_YAW = 30.0


class GazeCentre:
    """Де в людини екран: медіана напрямку погляду за останні кадри.

    На дзвінку людина здебільшого дивиться у свій екран, тож найчастіший напрямок погляду - це він і є.
    Вебкамера ж зазвичай над екраном: без цього погляд у екран нижче камери йшов як «вниз»."""

    def __init__(self):
        from collections import deque
        self.yaw, self.pitch = deque(maxlen=GAZE_HISTORY), deque(maxlen=GAZE_HISTORY)

    def update(self, yaw: float, pitch: float) -> tuple:
        self.yaw.append(yaw)
        self.pitch.append(pitch)
        if len(self.yaw) < GAZE_WARMUP:
            return 0.0, 0.0
        return (float(np.clip(np.median(self.yaw), -GAZE_CENTRE_YAW, GAZE_CENTRE_YAW)),
                float(np.clip(np.median(self.pitch), *GAZE_CENTRE_PITCH)))


def eye_angles(blendshapes: dict) -> tuple:
    """Поворот очей відносно голови з форм eyeLook*: (вбік, вгору), градуси; вбік «+» - до лівого боку людини.

    Це наближення, але воно тримається там, де трекінг FLAME ламається: на крайньому погляді вбік FLAME
    дає вдвічі менший кут, а при повернутій голові - взагалі протилежний (очі «назад до камери»).
    Геометрія райдужки в системі голови з тих самих точок MediaPipe збігається з цим на 0.99."""
    eye_yaw = EYE_SCALE_DEG * ((blendshapes.get("eyeLookOutLeft", 0) - blendshapes.get("eyeLookInLeft", 0)
                                + blendshapes.get("eyeLookInRight", 0) - blendshapes.get("eyeLookOutRight", 0)) / 2)
    eye_pitch = EYE_SCALE_DEG * ((blendshapes.get("eyeLookUpLeft", 0) + blendshapes.get("eyeLookUpRight", 0)
                                  - blendshapes.get("eyeLookDownLeft", 0) - blendshapes.get("eyeLookDownRight", 0)) / 2)
    return eye_yaw, eye_pitch


def screen_zone(off_yaw: float, off_pitch: float) -> str:
    """Зона погляду відносно центру екрана людини: «екран» усередині кутового прямокутника, інакше - бік,
    за яким вихід за межу більший (у частках півширини / піввисоти)."""
    across, upward = abs(off_yaw) / SCREEN_HALF_DEG[0], abs(off_pitch) / SCREEN_HALF_DEG[1]
    if across <= 1 and upward <= 1:
        return "екран"
    if across > upward:
        return "ліворуч" if off_yaw > 0 else "праворуч"
    return "вгору" if off_pitch > 0 else "вниз"


def gaze_from(blendshapes: dict, head: dict, centre=None) -> dict:
    """Погляд = поворот очей відносно голови (blendshapes eyeLook*) плюс поза самої голови.

    Достатньо для класифікації зон (екран / вбік / вниз), але не для точки на екрані."""
    eye_yaw, eye_pitch = eye_angles(blendshapes)
    yaw = head.get("yaw", 0.0) + eye_yaw
    pitch = head.get("pitch", 0.0) + eye_pitch
    centre_yaw, centre_pitch = centre.update(yaw, pitch) if centre is not None else (0.0, 0.0)
    off_yaw, off_pitch = yaw - centre_yaw, pitch - centre_pitch  # відносно власного екрана людини
    zone = screen_zone(off_yaw, off_pitch)
    return {"yaw": round(yaw, 1), "pitch": round(pitch, 1), "eye_yaw": round(eye_yaw, 1),
            "eye_pitch": round(eye_pitch, 1), "zone": zone,
            "центр": [round(centre_yaw, 1), round(centre_pitch, 1)]}


class NeutralBaseline:
    """Спокійне обличчя конкретної людини.

    MediaPipe на цілком нейтральному обличчі видає ненульові browDown чи eyeSquint - у когось 0.1, у когось 0.5.
    Без віднімання цієї власної «нульової точки» система стабільно бачить гнів або втому там, де їх немає.
    Беремо 20-й перцентиль кожної форми за останні BASELINE_FRAMES кадрів і міряємо відхилення вгору від нього."""

    def __init__(self):
        self.window: list = []

    def update(self, blendshapes: dict) -> dict:
        self.window.append(blendshapes)
        if len(self.window) > BASELINE_FRAMES:
            self.window.pop(0)
        if len(self.window) < BASELINE_MIN:
            return dict(blendshapes)
        names = blendshapes.keys()
        matrix = {name: np.array([frame.get(name, 0.0) for frame in self.window]) for name in names}
        corrected = {}
        for name, values in matrix.items():
            base = float(np.percentile(values, BASELINE_PERCENTILE))
            corrected[name] = round(float(np.clip((blendshapes[name] - base) / max(1.0 - base, 1e-6), 0.0, 1.0)), 4)
        return corrected

    @property
    def ready(self) -> bool:
        return len(self.window) >= BASELINE_MIN


class FaceAnalyzer:
    """Один аналізатор на один відеопотік: MediaPipe у режимі VIDEO вимагає зростаючих міток часу."""

    def __init__(self, num_faces: int = 1):
        from mediapipe import Image, ImageFormat
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._Image, self._ImageFormat = Image, ImageFormat
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(MODEL)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=num_faces,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)
        self.last_timestamp = 0
        self.previous_head = None
        self.baseline = NeutralBaseline()
        self.jaw_window: list = []
        self.slots: list = []  # місця облич у сітці Meet, у кожного своя нейтраль
        self.gaze_centre = GazeCentre()

    def close(self):
        self.landmarker.close()

    def analyze_many(self, rgb: np.ndarray, timestamp_ms: int) -> list:
        """Кілька облич в одному кадрі - режим «захоплення вікна Meet», де вся сітка учасників це один знімок.

        Калібрування нейтралі тут спільне на всіх, тож числа грубіші, ніж у покадровому режимі на плитку;
        для стабільного аналізу конкретної людини краще окремий потік на учасника."""
        timestamp_ms = max(int(timestamp_ms), self.last_timestamp + 1)
        self.last_timestamp = timestamp_ms
        image = self._Image(image_format=self._ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self.landmarker.detect_for_video(image, timestamp_ms)
        faces = []
        for index in range(len(result.face_blendshapes or [])):
            raw = {c.category_name: round(float(c.score), 4) for c in result.face_blendshapes[index]}
            matrix = (np.array(result.facial_transformation_matrixes[index])
                      if result.facial_transformation_matrixes else np.eye(4))
            head = head_angles(matrix)
            box = None
            if result.face_landmarks and index < len(result.face_landmarks):
                points = np.array([[p.x, p.y] for p in result.face_landmarks[index]])
                box = {"x": round(float(points[:, 0].mean()), 3), "y": round(float(points[:, 1].mean()), 3)}
            # плитки учасників у сітці Meet стоять на місці, тож прив'язуємо людину до позиції
            # і тримаємо для кожної свою нейтраль - інакше у половини «гнів» просто через їхнє спокійне обличчя
            slot = self._slot_for(box)
            corrected = slot.update(raw) if slot else raw
            aus = aus_from_blendshapes(corrected)
            emotions, emotion = emotions_from_aus(aus, corrected)
            if abs(head["yaw"]) > PROFILE_DEG:
                emotion = "профіль"
            calibrated = slot.ready if slot else False
            faces.append(FaceFrame(found=True, blendshapes=raw, aus=aus, emotions=emotions, emotion=emotion,
                                   head=head, gaze=gaze_from(raw, head, slot.gaze_centre if slot else None),
                                   signals={"позиція": box, "калібровано": calibrated,
                                            "надійність": "висока" if calibrated else "калібрування"}))
        return faces

    def _slot_for(self, box: dict | None):
        """Знаходить або заводить «місце» для обличчя за його позицією в кадрі (плитки Meet не стрибають)."""
        if not box:
            return None
        for slot in self.slots:
            if math.hypot(slot.x - box["x"], slot.y - box["y"]) < SLOT_RADIUS:
                slot.x, slot.y = box["x"], box["y"]
                return slot
        slot = NeutralBaseline()
        slot.x, slot.y = box["x"], box["y"]
        slot.gaze_centre = GazeCentre()
        self.slots.append(slot)
        return slot

    def analyze(self, rgb: np.ndarray, timestamp_ms: int) -> FaceFrame:
        timestamp_ms = max(int(timestamp_ms), self.last_timestamp + 1)
        self.last_timestamp = timestamp_ms
        image = self._Image(image_format=self._ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = self.landmarker.detect_for_video(image, timestamp_ms)
        if not result.face_blendshapes:
            self.previous_head = None
            return FaceFrame(found=False)

        raw = {c.category_name: round(float(c.score), 4) for c in result.face_blendshapes[0]}
        bbox = ()
        if result.face_landmarks:
            points = np.array([[p.x, p.y] for p in result.face_landmarks[0]])
            bbox = (float(points[:, 0].min()), float(points[:, 1].min()),
                    float(points[:, 0].max()), float(points[:, 1].max()))
        blendshapes = self.baseline.update(raw)  # відхилення від спокійного обличчя саме цієї людини
        matrix = np.array(result.facial_transformation_matrixes[0]) if result.facial_transformation_matrixes else np.eye(4)
        head = head_angles(matrix)
        aus = aus_from_blendshapes(blendshapes)
        emotions, emotion = emotions_from_aus(aus, blendshapes)
        profile = abs(head["yaw"]) > PROFILE_DEG
        if profile:  # краще чесне «не видно», ніж вигаданий гнів на боковому ракурсі
            emotion = "профіль"
        motion = 0.0
        if self.previous_head is not None:
            motion = float(np.hypot(head["yaw"] - self.previous_head["yaw"], head["pitch"] - self.previous_head["pitch"]))
        self.previous_head = head
        # моргання, мовлення й погляд рахуємо з сирих форм: там «нуль» і так означає спокій,
        # а віднімання бази зіпсувало б, наприклад, людину, яка весь час дивиться вбік
        # мова - це коливання рота, а не просто відкритий рот: позіх чи усмішка дають високий jawOpen без мови
        self.jaw_window.append(raw.get("jawOpen", 0.0))
        if len(self.jaw_window) > SPEAK_WINDOW:
            self.jaw_window.pop(0)
        jaw_spread = float(np.std(self.jaw_window)) if len(self.jaw_window) >= 4 else 0.0
        signals = {
            "моргання": round(max(raw.get("eyeBlinkLeft", 0), raw.get("eyeBlinkRight", 0)), 3),
            "рот відкритий": round(raw.get("jawOpen", 0), 3),
            "коливання рота": round(jaw_spread, 4),
            "говорить": bool(jaw_spread > SPEAK_SPREAD),
            "рух голови, град": round(motion, 1),
            "калібровано": self.baseline.ready,
            "надійність": "низька (профіль)" if profile else ("висока" if self.baseline.ready else "калібрування"),
        }
        return FaceFrame(found=True, blendshapes=blendshapes, aus=aus, emotions=emotions, emotion=emotion,
                         head=head, gaze=gaze_from(raw, head, self.gaze_centre), signals=signals, bbox=bbox)


def _self_test(path: str):
    import cv2

    frame = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if frame is None:
        raise SystemExit(f"не читається кадр: {path}")
    if frame.shape[2] == 4:
        frame = frame[:, :, :3]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    analyzer = FaceAnalyzer()
    result = analyzer.analyze(rgb, 0)
    analyzer.close()
    if not result.found:
        raise SystemExit("обличчя не знайдено")
    top_aus = sorted(result.aus.items(), key=lambda kv: -kv[1])[:5]
    print("емоція:", result.emotion, "| розподіл:", {k: v for k, v in sorted(result.emotions.items(), key=lambda kv: -kv[1])[:3]})
    print("голова:", result.head, "| погляд:", result.gaze)
    print("найактивніші AU:", [f"{code} {value:.2f} ({facs.BY_CODE[code].name_uk})" for code, value in top_aus])
    print("сигнали:", result.signals)
    print("ANALYSIS_OK")


if __name__ == "__main__":
    _self_test(sys.argv[1] if len(sys.argv) > 1 else "/root/work/self/self02hq/image/00100.png")
