"""Відтворення зустрічі аватаром: ті самі рухи, що були в розмові, плюс напрямок погляду у 3D.

Ідея: конвеєр HRAvatar під час трекінгу зберігає для КОЖНОГО кадру позу голови, очей і вираз
(`flame_params.json`). Тому після навчання модель можна «програти» саме тими параметрами - і вона
повторить розмову рух у рух. Погляд при цьому рахується не з картинки, а з трекінгу: поворот голови
помножений на поворот очних яблук FLAME.

Виходить відео з трьох панелей: кадр розмови, аватар і 3D-сцена, де видно, куди саме людина дивилась
у цей момент і де слід її погляду на уявному екрані.

Запуск: python replay.py --model <тека моделі> --data <тека даних> --out <файл.mp4> [--frames 600]
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/mnt/c/Windows/Fonts/segoeui.ttf"  # у OpenCV немає кирилиці, підписи малюємо через PIL


def put_text(image: np.ndarray, items: list) -> np.ndarray:
    """items: [(текст, x, y, колір)] у RGB."""
    canvas = Image.fromarray(image)
    draw = ImageDraw.Draw(canvas)
    for text, x, y, colour, size in items:
        draw.text((x, y), text, fill=colour, font=ImageFont.truetype(FONT, size))
    return np.array(canvas)

PIPELINE = Path("/mnt/g/face_diploma/pipeline")
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))

SCREEN_DISTANCE = 0.55  # метрів до уявного екрана
SCREEN_SIZE = (0.52, 0.30)  # ширина й висота уявного екрана, метри (приблизно 24 дюйми)
FLOOR_Y = -0.34  # рівень столу під головою, щоб сцена мала на чому стояти
TRAIL = 60  # скільки останніх точок погляду лишати слідом

# Віртуальна камера 3D-панелі: стоїмо збоку-згори-позаду людини, щоб в одному кадрі було видно
# і її голову, і екран, і куди саме б'є промінь погляду.
EYE = np.array([0.92, 0.46, -0.92])
TARGET = np.array([0.0, -0.02, 0.30])
FOCAL = 1.50  # у частках розміру панелі


def _view() -> np.ndarray:
    forward = TARGET - EYE
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 1.0, 0.0]))
    right = right / np.linalg.norm(right)
    return np.stack([right, np.cross(right, forward), forward])


VIEW = _view()


def project(point, size: int) -> tuple:
    """Перспективна проєкція точки сцени у пікселі панелі."""
    local = VIEW @ (np.asarray(point, float) - EYE)
    depth = max(float(local[2]), 1e-3)
    focal = size * FOCAL
    return (int(size * 0.5 + focal * local[0] / depth), int(size * 0.545 - focal * local[1] / depth))


def depth_of(point) -> float:
    return max(float((VIEW @ (np.asarray(point, float) - EYE))[2]), 1e-3)


def rodrigues(vector: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(vector))
    if angle < 1e-8:
        return np.eye(3)
    axis = vector / angle
    cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * (cross @ cross)


def gaze_direction(pose: np.ndarray) -> np.ndarray:
    """Напрямок погляду у системі камери: поворот голови (глобальний + шия) × поворот очей FLAME.

    Порядок у fullposecode: [глобальний 3, шия 3, щелепа 3, очі 6]."""
    head = rodrigues(pose[0:3]) @ rodrigues(pose[3:6])
    eyes = rodrigues((pose[9:12] + pose[12:15]) / 2) if len(pose) >= 15 else np.eye(3)
    direction = head @ eyes @ np.array([0.0, 0.0, 1.0])
    return direction / max(np.linalg.norm(direction), 1e-8)


def screen_hit(direction: np.ndarray) -> tuple | None:
    """Де промінь погляду протикає площину екрана (метри від центру) і чи влучив у сам екран.

    Повертає (x, y, у межах екрана) або None, якщо людина дивиться взагалі в інший бік."""
    if direction[2] <= 0.05:
        return None
    scale = SCREEN_DISTANCE / direction[2]
    x, y = float(direction[0] * scale), float(direction[1] * scale)
    inside = abs(x) <= SCREEN_SIZE[0] / 2 and abs(y) <= SCREEN_SIZE[1] / 2
    return x, y, inside


def _blend(canvas: np.ndarray, layer: np.ndarray, alpha: float) -> None:
    cv2.addWeighted(layer, alpha, canvas, 1 - alpha, 0, dst=canvas)


def draw_scene(direction: np.ndarray, trail: list, size: int = 512) -> np.ndarray:
    """3D-сцена: стіл, голова, уявний екран попереду й промінь погляду зі слідом на екрані."""
    canvas = np.full((size, size, 3), 0, np.uint8)
    canvas[:] = (13, 17, 28)
    half_w, half_h = SCREEN_SIZE[0] / 2, SCREEN_SIZE[1] / 2
    screen_bottom = -half_h + 0.04  # екран трохи піднятий над столом, як монітор на підставці
    screen_top = screen_bottom + SCREEN_SIZE[1]
    lift = screen_bottom + half_h  # зсув точок влучання до реальної висоти екрана

    # 1. Стіл: сітка дає відчуття глибини й масштабу
    for offset in np.arange(-0.45, 0.46, 0.09):
        cv2.line(canvas, project((offset, FLOOR_Y, -0.25), size), project((offset, FLOOR_Y, 0.75), size),
                 (34, 42, 62), 1, cv2.LINE_AA)
    for depth in np.arange(-0.25, 0.76, 0.1):
        cv2.line(canvas, project((-0.45, FLOOR_Y, depth), size), project((0.45, FLOOR_Y, depth), size),
                 (34, 42, 62), 1, cv2.LINE_AA)

    # 2. Монітор: підставка, скло, рамка
    cv2.line(canvas, project((0.0, screen_bottom, SCREEN_DISTANCE), size),
             project((0.0, FLOOR_Y, SCREEN_DISTANCE), size), (70, 84, 115), 3, cv2.LINE_AA)
    cv2.line(canvas, project((-0.08, FLOOR_Y, SCREEN_DISTANCE), size),
             project((0.08, FLOOR_Y, SCREEN_DISTANCE), size), (70, 84, 115), 3, cv2.LINE_AA)
    corners = [(-half_w, screen_top, SCREEN_DISTANCE), (half_w, screen_top, SCREEN_DISTANCE),
               (half_w, screen_bottom, SCREEN_DISTANCE), (-half_w, screen_bottom, SCREEN_DISTANCE)]
    quad = np.array([project(point, size) for point in corners], np.int32)
    glass = canvas.copy()
    cv2.fillPoly(glass, [quad], (46, 74, 128))
    _blend(canvas, glass, 0.55)
    for part in np.linspace(0.12, 0.88, 4):  # натяк на вміст екрана
        height = screen_top - part * SCREEN_SIZE[1]
        cv2.line(canvas, project((-half_w + 0.02, height, SCREEN_DISTANCE), size),
                 project((half_w - 0.02, height, SCREEN_DISTANCE), size), (58, 86, 140), 1, cv2.LINE_AA)
    cv2.polylines(canvas, [quad], True, (120, 158, 220), 2, cv2.LINE_AA)

    # 3. Слід погляду на склі екрана: старі точки тьмяніші й дрібніші
    recent = trail[-TRAIL:]
    layer = canvas.copy()
    for index, point in enumerate(recent):
        weight = (index + 1) / max(len(recent), 1)
        inside = len(point) < 3 or point[2]
        colour = (134, 239, 172) if inside else (252, 165, 165)
        cv2.circle(layer, project((point[0], point[1] + lift, SCREEN_DISTANCE), size),
                   max(1, int(1 + 4 * weight)), tuple(int(c * (0.35 + 0.65 * weight)) for c in colour),
                   -1, cv2.LINE_AA)
    _blend(canvas, layer, 0.85)

    # 4. Промінь погляду від голови
    hit = screen_hit(direction)
    on_screen = bool(hit and hit[2])
    end = np.array([hit[0], hit[1] + lift, SCREEN_DISTANCE]) if hit is not None else direction * 0.75
    accent = (134, 239, 172) if on_screen else (248, 113, 113)
    ray = canvas.copy()
    cv2.line(ray, project((0.0, 0.0, 0.0), size), project(end, size), accent, 2, cv2.LINE_AA)
    _blend(canvas, ray, 0.9)
    if hit is not None:
        cv2.circle(canvas, project(end, size), int(size * 0.020), accent, -1, cv2.LINE_AA)
        cv2.circle(canvas, project(end, size), int(size * 0.032), accent, 1, cv2.LINE_AA)

    # 5. Голова: куля з тінню на столі й «носом» у бік погляду
    radius = size * FOCAL * 0.085 / depth_of((0.0, 0.0, 0.0))
    shadow = canvas.copy()
    cv2.ellipse(shadow, project((0.0, FLOOR_Y, 0.0), size), (int(radius * 1.2), int(radius * 0.4)),
                0, 0, 360, (6, 9, 16), -1, cv2.LINE_AA)
    _blend(canvas, shadow, 0.7)
    cv2.line(canvas, project((0.0, FLOOR_Y, 0.0), size), project((0.0, -0.09, 0.0), size),
             (70, 84, 115), 2, cv2.LINE_AA)
    head_pixel = project((0.0, 0.0, 0.0), size)
    cv2.circle(canvas, head_pixel, int(radius), (56, 70, 100), -1, cv2.LINE_AA)
    cv2.circle(canvas, head_pixel, int(radius), (150, 176, 220), 2, cv2.LINE_AA)
    cv2.line(canvas, head_pixel, project(direction * 0.11, size), (226, 232, 240), 2, cv2.LINE_AA)

    label = "дивиться в екран" if on_screen else ("дивиться повз екран" if hit else "відвернувся")
    return put_text(canvas, [
        (label, 14, size - 34, accent, 18),
        ("екран 24\u2033 за 55\u202fсм", size - 152, size - 32, (110, 126, 156), 14),
        ("голова", max(8, head_pixel[0] - int(radius)), head_pixel[1] + int(radius) + 6,
         (148, 163, 190), 14),
    ])


def draw_timeline(width: int, height: int, marks: list, current: int, fps: int) -> np.ndarray:
    """Смуга уваги за всю розмову: зелене - дивився в екран, червоне - ні, біла риска - поточний кадр.

    Майбутнє малюємо приглушеним, уже програне - яскравим: видно і контекст, і де ми зараз."""
    strip = np.full((height, width, 3), 0, np.uint8)
    strip[:] = (10, 13, 22)
    top, bottom = 28, height - 22
    total = max(len(marks), 1)
    for x in range(width):
        index = min(total - 1, int(x * total / width))
        played = index <= current
        if marks[index]:
            strip[top:bottom, x] = (74, 194, 128) if played else (30, 76, 54)
        else:
            strip[top:bottom, x] = (214, 92, 100) if played else (72, 34, 40)
    cursor = int(min(current, total - 1) * width / total)
    cv2.line(strip, (cursor, top - 7), (cursor, bottom + 7), (255, 255, 255), 2, cv2.LINE_AA)
    labels = [("увага на екрані за всю розмову", 14, 5, (148, 163, 190), 15)]
    for part in range(1, 4):
        x = int(width * part / 4)
        seconds = int(total * part / 4 / max(fps, 1))
        cv2.line(strip, (x, bottom), (x, bottom + 5), (80, 94, 120), 1)
        labels.append((f"{seconds // 60:02d}:{seconds % 60:02d}", x - 18, bottom + 3, (110, 126, 156), 13))
    return put_text(strip, labels)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--fps", type=int, default=20)
    args = ap.parse_args()

    from hravatar_drive import HRAvatarDriver, to_uint8  # noqa: E402 - імпорт переходить у корінь HRAvatar

    driver = HRAvatarDriver(str(args.model), split="train")
    work = Path("/root/work/tmp/replay")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    total = min(args.frames, len(driver.dataset))

    # Прохід 1: погляд за всі кадри. Пози беруться з трекінгу й не потребують рендеру, тому це
    # секунди - зате смуга уваги внизу кадру показує всю розмову, а не тільки вже побачене.
    directions, hits, marks = [], [], []
    for index in range(total):
        direction = gaze_direction(driver.camera(index).full_pose_code[0].detach().cpu().numpy())
        hit = screen_hit(direction)
        directions.append(direction)
        hits.append(hit)
        marks.append(bool(hit and hit[2]))
    looking_total = sum(marks)

    # Прохід 2: рендер аватара й складання кадру
    strip_height = 74
    trail: list = []
    for index in range(total):
        item = driver.dataset[index]
        rendered = to_uint8(driver.render(driver.camera(index), smirk_image=item.warped_image)["render"])
        original = to_uint8(item.original_image)
        if hits[index] is not None:
            trail.append(hits[index])
        size = rendered.shape[0]
        frame = np.hstack([original, rendered, draw_scene(directions[index], trail, size)])
        seconds = index / args.fps
        share = 100 * sum(marks[:index + 1]) / (index + 1)
        frame = put_text(frame, [
            ("кадр розмови", 14, 12, (235, 235, 235), 19),
            ("аватар відтворює рухи", size + 14, 12, (235, 235, 235), 19),
            ("погляд у просторі", 2 * size + 14, 12, (235, 235, 235), 19),
            (f"{int(seconds // 60):02d}:{int(seconds % 60):02d}", 14, size - 34, (147, 163, 192), 18),
            (f"в екран: {share:.0f}% часу", 2 * size + 14, 40, (147, 163, 192), 16),
        ])
        frame = np.vstack([frame, draw_timeline(frame.shape[1], strip_height, marks, index, args.fps)])
        cv2.imwrite(str(work / f"{index:05d}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps),
                    "-i", str(work / "%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "20", str(args.out)], check=True)
    switches = sum(1 for a, b in zip(marks, marks[1:]) if a != b)
    summary = {"кадрів": total, "дивився в екран, %": round(100 * looking_total / max(total, 1), 1),
               "відводив погляд, разів": switches // 2, "секунд": round(total / max(args.fps, 1), 1),
               "відео": str(args.out)}
    text = json.dumps(summary, ensure_ascii=False, indent=1)
    (args.model / "replay.json").write_text(text, encoding="utf-8")
    # копія поруч із відео: саме цю теку бачить вебсервіс, і з неї бере цифри для сторінки аватара
    (args.out.parent / "replay.json").write_text(text, encoding="utf-8")
    print("REPLAY_OK", json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
