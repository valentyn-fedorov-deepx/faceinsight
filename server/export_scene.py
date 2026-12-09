"""Експорт навченого аватара у 3D-сцену для браузера: справжні гаусіани + реальне відео запису.

Що вивантажується:
- splats.bin - гаусіани моделі (центр, масштаб, орієнтація, прозорість, колір, ваги скінінгу).
  Це та сама геометрія, яку рендерить HRAvatar, тому в браузері виходить не хмара точок, а суцільна
  голова. Колір «запечений» із реального рендеру моделі: гаусіану проєктуємо в кадр, де її видно,
  і беремо звідти освітлення (рендер / альбедо). Так зберігається і деталь альбедо, і світло.
- anim.bin - на кожен кадр 6 матриць суглобів FLAME (288 байтів). Голову рухає лінійний скінінг
  у вершинному шейдері браузера - тими самими вагами, що й у моделі.
- video.mp4 - незамасковані кропи з запису (image_rgb), кадр у кадр синхронні зі сценою.
- scene.json - частота кадрів, промені погляду, влучання в екран, зведення.

Система координат переглядача: FLAME, зсунутий у центр голови й масштабований так, що висота голови
дорівнює HEAD_HEIGHT метрів. Оскільки суглобові матриці діють у одиницях FLAME, їх перераховуємо:
v = s*(A p) - o  =>  A' = [R | R o + s t - o], де p' = s p - o - вивантажена точка спокою.

Запуск: python export_scene.py --model <тека моделі> --out <тека сцени> [--frames 0]
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import time
import sys
from copy import copy
from pathlib import Path

import numpy as np
import torch

PIPELINE = Path("/mnt/g/face_diploma/pipeline")
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))

from analysis import (GAZE_CENTRE_PITCH, GAZE_CENTRE_YAW, MODEL as FACE_MODEL,  # noqa: E402 - одна модель
                      SCREEN_HALF_DEG, eye_angles)                                  # з живим аналізом

HEAD_HEIGHT = 0.235        # метрів: середня висота голови, щоб сцена була в людських одиницях
SCREEN_FROM_EYES = 0.60    # метрів від очей до уявного монітора
# той самий кутовий прямокутник, що й «в екран» у живій панелі: ±22° × ±14° = 48×30 см за 60 см
SCREEN_SIZE = tuple(2 * SCREEN_FROM_EYES * math.tan(math.radians(half)) for half in SCREEN_HALF_DEG)
# де може бути центр екрана відносно камери - ті самі межі, що в GazeCentre живої панелі
SCREEN_SHIFT_DOWN, SCREEN_SHIFT_UP = (SCREEN_FROM_EYES * math.tan(math.radians(a)) for a in GAZE_CENTRE_PITCH)
SCREEN_SHIFT_X = SCREEN_FROM_EYES * math.tan(math.radians(GAZE_CENTRE_YAW))
BAKE_YAWS = (0, 35, -35, 65, -65)
EXPRESSION_COMPONENTS = 12  # 10 дають 95% варіації виразу розмови, 12 - із запасом
TEXTURE_WIDTH = 1024        # має збігатися з TEX_W у переглядачі  # градуси повороту шиї для запікання кольору


def rodrigues(vector: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(vector))
    if angle < 1e-8:
        return np.eye(3)
    axis = vector / angle
    cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * cross + (1 - math.cos(angle)) * (cross @ cross)


def mean_rotation(rotvecs: list) -> np.ndarray:
    """Середній поворот: середнє матриць, спроєктоване назад на обертання (SVD)."""
    total = sum(rodrigues(np.asarray(v, dtype=np.float64)) for v in rotvecs) / max(len(rotvecs), 1)
    u, _, vt = np.linalg.svd(total)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    return rotation


def plane_hit(origin: np.ndarray, direction: np.ndarray, plane_z: float) -> np.ndarray:
    """Куди промінь погляду влучає в площину екрана z = plane_z (система камери)."""
    if direction[2] <= 1e-3:
        return origin + direction * 1.2
    return origin + direction * ((plane_z - origin[2]) / direction[2])


def eye_turns(paths: list) -> list:
    """Поворот очей відносно голови в кожному кадрі - з MediaPipe (eyeLook*), тією ж формулою, що в панелі.

    Трекінг FLAME підбирає очі за двома точками райдужки, і на крайньому погляді вбік давав удвічі менший
    кут, ніж показує райдужка в куті ока, а при повернутій голові - протилежний знак: очі «назад до камери»,
    і промінь ішов в екран, хоча людина дивилась повз. Кадр без обличчя - None (там лишається FLAME).
    Медіана трьох сусідніх кадрів гасить тремтіння форм."""
    from PIL import Image as PILImage
    from mediapipe import Image, ImageFormat
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    options = vision.FaceLandmarkerOptions(base_options=mp_python.BaseOptions(model_asset_path=str(FACE_MODEL)),
                                           running_mode=vision.RunningMode.VIDEO, num_faces=1,
                                           output_face_blendshapes=True)
    landmarker = vision.FaceLandmarker.create_from_options(options)
    raw = []
    try:
        for number, name in enumerate(paths):
            frame = Path(name)
            natural = frame.parent.parent / "image_rgb" / frame.name  # незамаскований кроп - MediaPipe певніший
            rgb = np.asarray(PILImage.open(natural if natural.exists() else frame).convert("RGB"))
            result = landmarker.detect_for_video(Image(image_format=ImageFormat.SRGB, data=np.ascontiguousarray(rgb)),
                                                 number * 250)
            shapes = ({c.category_name: c.score for c in result.face_blendshapes[0]}
                      if result.face_blendshapes else None)
            raw.append(eye_angles(shapes) if shapes else None)
    finally:
        landmarker.close()
    smoothed = []
    for index, angle in enumerate(raw):
        near = [a for a in raw[max(0, index - 1):index + 2] if a is not None]
        smoothed.append(None if angle is None else (float(np.median([a[0] for a in near])),
                                                    float(np.median([a[1] for a in near]))))
    return smoothed


def calibrate_screen(points: list, forward: list) -> tuple:
    """Центр екрана в площині камери - медіана точок погляду, у межах розумного розташування."""
    valid = [p[:2] for p, ok in zip(points, forward) if ok]
    if len(valid) < 10:
        return (0.0, 0.0)
    median = np.median(np.asarray(valid), axis=0)
    return (float(np.clip(median[0], -SCREEN_SHIFT_X, SCREEN_SHIFT_X)),
            float(np.clip(median[1], SCREEN_SHIFT_DOWN, SCREEN_SHIFT_UP)))


@torch.no_grad()
def bake_colours(driver, model, cam, albedo: torch.Tensor, yaws: tuple = BAKE_YAWS) -> tuple:
    """Колір кожної гаусіани - прямо з рендеру моделі.

    Перша спроба множила альбедо на освітлення з рендеру, але в альбедо цієї моделі «зашиті» сині
    відблиски монітора (PBR-розклад так буває: модель кладе відблиск у колір, а потім гасить його
    освітленням). Тому беремо сам рендер: проєктуємо центри гаусіан у кадр, і тим, що лежать на видимій
    поверхні (глибина збігається з картою глибин), дістається колір пікселя. Ракурсів кілька - повороти
    шиї, щоб покрити й щоки, й вуха. Невидимим (потилиця) - альбедо, підтягнуте загальним тоном рендеру."""
    count = albedo.shape[0]
    total = torch.zeros((count, 3), device=albedo.device)
    weight = torch.zeros(count, device=albedo.device)
    tone = torch.ones(3, device=albedo.device)
    for yaw in yaws:
        neck = torch.tensor([[0.0, math.radians(yaw), 0.0]])
        out = driver.render(cam, neck=neck)
        image, albedo_map, depth = out["render"].clamp(0, 1), out["albedo"].clamp(0, 1), out["depth"]
        height, width = image.shape[1:]
        if yaw == 0:
            front = depth[0] > 0
            tone = (image[:, front].sum(dim=1) / albedo_map[:, front].sum(dim=1).clamp(min=1e-6)).clamp(0.4, 1.6)
        xyz = model.get_deform_xyz
        homo = torch.cat([xyz, torch.ones_like(xyz[:, :1])], dim=1)
        view = homo @ cam.world_view_transform.to(xyz.device)
        proj = homo @ cam.full_proj_transform.to(xyz.device)
        ndc = proj[:, :3] / proj[:, 3:4].clamp(min=1e-6)
        u = (((ndc[:, 0] + 1) * width - 1) / 2).round().long()
        v = (((ndc[:, 1] + 1) * height - 1) / 2).round().long()
        inside = (u >= 0) & (u < width) & (v >= 0) & (v < height) & (view[:, 2] > 0)
        uu, vv = u.clamp(0, width - 1), v.clamp(0, height - 1)
        surface = depth[0, vv, uu]
        visible = inside & (surface > 0) & ((view[:, 2] - surface).abs() < 0.025 * surface.clamp(min=1e-3))
        strength = 1.0 if yaw == 0 else 0.6  # фронтальний ракурс найнадійніший
        # Деталь: піксель - це суміш багатьох гаусіан, тож без поправки всі вони отримали б один колір
        # і брови з оправою розмилися б. Тому множимо колір пікселя на те, наскільки ця гаусіана
        # світліша чи темніша за середнє альбедо в пікселі. Яскравісно, не по каналах - щоб сині плями
        # альбедо не повернулись: вони є і в гаусіані, і в пікселі, тож відношення для них близьке до 1.
        lum = lambda t: 0.299 * t[..., 0] + 0.587 * t[..., 1] + 0.114 * t[..., 2]
        own = lum(albedo)
        local = lum(albedo_map[:, vv, uu].T).clamp(min=0.03)
        detail = (own / local).clamp(0.55, 1.8)[:, None]
        total[visible] += (image[:, vv, uu].T * detail)[visible] * strength
        weight[visible] += strength
        print(f"   запікання {yaw:+d}°: видно {int(visible.sum())} з {count} гаусіан", flush=True)
    seen = weight > 0
    colour = (albedo * tone[None]).clamp(0, 1)
    colour[seen] = total[seen] / weight[seen, None]
    # невидимим при запіканні - колір побачених сусідів, а не альбедо: на незнайомих ділянках воно
    # випадкове, і звідти бралась райдуга на боках голови
    import splat_colour
    rest = model.get_xyz.detach()
    base, _ = splat_colour.inpaint_unseen(rest, torch.logit(colour.clamp(0.02, 0.98)),
                                          torch.zeros(colour.shape[0], 3, 3, device=colour.device), seen)
    return torch.sigmoid(base).clamp(0, 1), float(seen.float().mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=0, help="0 - усі кадри запису")
    args = ap.parse_args()

    from hravatar_drive import HRAvatarDriver  # noqa: E402 - імпорт переходить у корінь HRAvatar
    from scene.data_loader import TrackedData
    from scene.flame import batch_rodrigues, batch_rigid_transform

    driver = HRAvatarDriver(str(args.model), split="train")
    model = driver.gaussians
    source = Path(driver.args.source_path)
    # тестова частина - це кінець запису; без неї сцена обривалась би на кілька секунд раніше відео
    test = TrackedData(str(source), driver.args, split="test", pre_load=False)
    cams = list(driver.dataset.cam_params_list) + list(test.cam_params_list)
    paths = list(driver.dataset.imagepath_list) + list(test.imagepath_list)
    if args.frames:
        cams, paths = cams[:args.frames], paths[:args.frames]
    info = json.loads((source / "prep_info.json").read_text()) if (source / "prep_info.json").exists() else {}
    fps = float(info.get("fps") or 10.0)
    print(f"кадрів {len(cams)}, {fps:g} кадрів/с", flush=True)

    # 0. Міміка: SMIRK по кожному кадру - вираз (50), повіки (2), щелепа (3). Саме на ній модель
    #    навчалась, тож і щелепу беремо звідси, а не з трекінгу.
    train_count = len(driver.dataset.cam_params_list)
    started = time.time()
    faces = []
    for number in range(len(cams)):
        item = driver.dataset[number] if number < train_count else test[number - train_count]
        params = driver.smirk_params(item.warped_image)
        faces.append({"expression": params["expression"], "jaw": params["jaw"], "eyelids": params["eyelids"]})
    print(f"   міміка: {len(faces)} кадрів за {time.time() - started:.0f} с", flush=True)
    codes = torch.stack([face["expression"][0] for face in faces]).numpy().astype(np.float64)
    mean_code = codes.mean(axis=0)
    _, singular, vt = np.linalg.svd(codes - mean_code, full_matrices=False)
    components = min(EXPRESSION_COMPONENTS, vt.shape[0])
    principal = vt[:components]                                   # K x 50
    coefficients = (codes - mean_code) @ principal.T              # кадри x K
    energy = float(np.sum(singular[:components] ** 2) / max(np.sum(singular ** 2), 1e-12))
    eyelids = torch.stack([face["eyelids"][0] for face in faces]).numpy()  # кадри x 2

    # 1. Поза спокою: нульова поза й нейтральний вираз - тоді ніяких поправок від пози кадру
    #    у точках немає, і суглобові матриці кожного кадру діють на чисту геометрію.
    pose_size = cams[0].full_pose_code.shape
    frontal = min(range(len(cams)), key=lambda i: abs(float(cams[i].full_pose_code[0, 1]))
                  + abs(float(cams[i].full_pose_code[0, 4])))
    rest_cam = copy(cams[frontal])
    rest_cam.full_pose_code = torch.zeros(pose_size)
    driver.render(rest_cam)
    rest = model.transform_dict["xyz_posed"][0].detach()
    directions = model.expression_dirs.detach()                    # гаусіани x 3 x 50
    device_e = directions.device
    to_dirs = lambda vector: torch.einsum("l,nkl->nk", torch.as_tensor(vector, dtype=torch.float32,
                                                                       device=device_e), directions)
    rest = rest + to_dirs(mean_code)                               # середній вираз - у позу спокою
    basis = torch.stack([to_dirs(component) for component in principal]
                        + [model.l_eyelid_dirs.detach(), model.r_eyelid_dirs.detach()])  # (K+2) x N x 3
    weights = model.lbs_weights_t.detach()
    opacity = model.get_opacity.detach().squeeze(-1)
    scaling = model.get_scaling.detach()                       # одиниці FLAME
    rotation = torch.nn.functional.normalize(model.get_rotation.detach(), dim=1)  # w, x, y, z
    albedo = model.get_albedo.detach().clamp(0, 1)

    # 2. Колір із реального рендеру (у справжній позі фронтального кадру)
    import splat_colour
    _, trusted = splat_colour.trusted_yaws(cams)
    print(f"   кут голови в записі (95-й перцентиль + запас): до {trusted:.0f}°", flush=True)
    # старт - лише з фронтального кадру: штучні повороти голови для людини, що не крутила головою,
    # уже під 15° дають шум моделі; невидиме далі домальовують сусіди
    colour, coverage = bake_colours(driver, model, cams[frontal], albedo, yaws=(0,))
    # Запікання - лише старт: далі колір від ракурсу підбирається під справжній рендер моделі.
    # На відкладених кадрах це 38.3 дБ схожості проти 23.7 у запікання (quality_lab.py).
    base, slope, seen = splat_colour.distil(driver, model, cams, colour, faces=faces,
                                            log=lambda text: print(text, flush=True))
    base, slope = splat_colour.inpaint_unseen(rest, base, slope, seen)
    unseen_share = float((~seen).float().mean())
    print(f"   домальовано кольором сусідів: {100 * unseen_share:.0f}% гаусіан (камера їх не бачила)", flush=True)

    # 3. Відсів: майже прозорі нічого не дають, а гігантські «клякси» лізуть крізь обличчя
    largest = scaling.max(dim=1).values
    keep = (opacity > 0.02) & (largest < torch.quantile(largest, 0.995))
    index = torch.nonzero(keep).squeeze(-1)

    rest = rest[index].cpu().numpy().astype(np.float64)
    weights = weights[index].cpu().numpy()
    scaling = scaling[index].cpu().numpy()
    rotation = rotation[index].cpu().numpy()
    opacity = opacity[index].cpu().numpy()
    colour = colour[index].cpu().numpy()
    basis = basis[:, index].cpu().numpy().astype(np.float64)
    base = base[index].cpu().numpy().astype(np.float32)
    slope = slope[index].reshape(-1, 9).cpu().numpy().astype(np.float32)

    # 4. Одиниці переглядача
    span = float(np.percentile(rest[:, 1], 99.5) - np.percentile(rest[:, 1], 0.5))
    s = HEAD_HEIGHT / max(span, 1e-6)
    centre = rest.mean(axis=0)
    offset = s * centre
    points = (s * rest - offset).astype(np.float32)

    # 5. Шия без штучного згину + «верх» сцени
    from scipy.spatial.transform import Rotation
    neck_mean = mean_rotation([cam.full_pose_code[0, 3:6].cpu().numpy() for cam in cams])
    def resplit(code: np.ndarray) -> np.ndarray:
        """Той самий поворот голови, але середній поворот шиї - у глобальному суглобі."""
        code = code.copy()
        code[0:3] = Rotation.from_matrix(rodrigues(code[0:3]) @ neck_mean).as_rotvec()
        code[3:6] = Rotation.from_matrix(neck_mean.T @ rodrigues(code[3:6])).as_rotvec()
        return code
    # середній поворот уже без згину - це кут, під яким камера дивилась на людину
    upright = mean_rotation([resplit(cam.full_pose_code[0].cpu().numpy())[0:3] for cam in cams]).T

    # 6. Покадрово: суглоби (у системі переглядача), очі, погляд
    started = time.time()
    turns = eye_turns(paths)
    measured = sum(turn is not None for turn in turns)
    print(f"   очі з MediaPipe: {measured} з {len(turns)} кадрів за {time.time() - started:.0f} с", flush=True)
    joints, eyes_all, looks = [], [], []
    camera_origins, camera_looks = [], []
    device = model.flame_joint_center.device
    for index, (cam, face) in enumerate(zip(cams, faces)):
        pose = cam.full_pose_code.clone().to(device)
        pose[:, 6:9] = face["jaw"].to(device)  # щелепа - зі SMIRK, як під час навчання моделі
        # Перерозподіл переносить середній поворот шиї на кореневий суглоб, а це інша точка обертання:
        # голова зсунулась би на 2-3 см, а з нею очі й промені. Тож рахуємо обидва варіанти і зсуваємо
        # все так, щоб очі лишились точно там, де їх поставив трекер.
        original_rot = batch_rodrigues(pose.view(-1, 3), dtype=torch.float32).view([1, -1, 3, 3])
        original, _ = batch_rigid_transform(original_rot, model.flame_joint_center, model.rot_parents,
                                            dtype=torch.float32)
        skinned = torch.as_tensor(resplit(pose[0].cpu().numpy()), dtype=torch.float32, device=device)[None]
        rot = batch_rodrigues(skinned.view(-1, 3), dtype=torch.float32).view([1, -1, 3, 3])
        posed, transforms = batch_rigid_transform(rot, model.flame_joint_center, model.rot_parents,
                                                  dtype=torch.float32)
        shift = (original[0, 3:5].mean(dim=0) - posed[0, 3:5].mean(dim=0)).cpu().numpy()  # одиниці FLAME
        posed = posed + torch.as_tensor(shift, device=posed.device)
        mats = torch.cat([transforms, torch.eye(4, device=device)[None, None]], dim=1)[0].cpu().numpy()
        frame_joints = np.zeros((6, 3, 4), np.float32)
        for j in range(6):
            r, t = mats[j, :3, :3], mats[j, :3, 3]
            frame_joints[j, :, :3] = upright @ r
            frame_joints[j, :, 3] = upright @ (r @ offset + s * (t + shift) - offset)
        joints.append(frame_joints.reshape(-1))

        code = pose[0].cpu().numpy()
        head = rodrigues(code[0:3]) @ rodrigues(code[3:6])  # поворот голови - з трекінгу, він надійний
        if turns[index] is not None:
            yaw, pitch = (math.radians(angle) for angle in turns[index])
            eye_dir = np.array([math.sin(yaw) * math.cos(pitch), math.sin(pitch), math.cos(yaw) * math.cos(pitch)])
        else:  # MediaPipe обличчя не знайшов - лишається поворот очей із трекінгу
            eye_rot = rodrigues((code[9:12] + code[12:15]) / 2) if len(code) >= 15 else np.eye(3)
            eye_dir = eye_rot @ np.array([0.0, 0.0, 1.0])
        look = head @ eye_dir
        look = look / max(np.linalg.norm(look), 1e-8)
        eyes = s * posed[0, 3:5].cpu().numpy() - offset          # два ока в одиницях переглядача
        eyes_all.append((eyes @ upright.T).reshape(-1))
        looks.append(upright @ look)
        camera_origins.append(eyes.mean(axis=0))                # погляд і влучання - у системі камери
        camera_looks.append(look)

    # Площина екрана - за SCREEN_FROM_EYES перед очима (середня глибина очей за запис), а не від центру голови
    plane_z = float(np.mean([origin[2] for origin in camera_origins])) + SCREEN_FROM_EYES
    camera_points = [plane_hit(origin, look, plane_z) for origin, look in zip(camera_origins, camera_looks)]
    # Екран - там, куди людина найчастіше дивилась (у межах розумного), а не обов'язково на камері
    screen_shift = calibrate_screen(camera_points, [look[2] > 0.05 for look in camera_looks])
    inside_all = [bool(look[2] > 1e-3
                       and abs(point[0] - screen_shift[0]) <= SCREEN_SIZE[0] / 2
                       and abs(point[1] - screen_shift[1]) <= SCREEN_SIZE[1] / 2)
                  for point, look in zip(camera_points, camera_looks)]
    hits = [upright @ point for point in camera_points]
    screen_centre = upright @ np.array([screen_shift[0], screen_shift[1], plane_z])

    args.out.mkdir(parents=True, exist_ok=True)
    count = points.shape[0]
    blob = b"".join([
        points.tobytes(),                                                   # N x 3 f32
        (scaling * s).astype(np.float32).tobytes(),                         # N x 3 f32
        rotation.astype(np.float32).tobytes(),                              # N x 4 f32 (w x y z)
        base.tobytes(),                                                     # N x 3 f32: логіти кольору
        slope.tobytes(),                                                    # N x 9 f32: W, рядками
        (np.clip(opacity, 0, 1) * 255).round().astype(np.uint8).tobytes(),  # N u8
        (np.clip(weights, 0, 1) * 255).round().astype(np.uint8).tobytes(),  # N x 6 u8
    ])
    (args.out / "splats.bin").write_bytes(blob)
    (args.out / "anim.bin").write_bytes(np.asarray(joints, np.float32).tobytes())
    # Форми обличчя: кожна компонента - N гаусіан x (x, y, z, 0) у половинній точності, доповнена до
    # повних рядків текстури: тоді браузер вантажить файл у текстуру як є, без перепакування.
    rows = -(-count // TEXTURE_WIDTH)
    shapes = np.zeros((basis.shape[0], rows * TEXTURE_WIDTH, 4), np.float16)
    shapes[:, :count, :3] = (basis * s).astype(np.float16)
    (args.out / "expr.bin").write_bytes(shapes.tobytes())
    (args.out / "points.bin").unlink(missing_ok=True)  # стара хмара точок більше не потрібна

    # 6. Відео запису: незамасковані кропи у тому ж порядку, що й кадри сцени
    frames_dir = Path("/root/work/tmp/scene_video")
    shutil.rmtree(frames_dir, ignore_errors=True)
    frames_dir.mkdir(parents=True)
    used = 0
    for number, path in enumerate(paths):
        rgb = Path(path).parent.parent / "image_rgb" / Path(path).name
        source_frame = rgb if rgb.exists() else Path(path)
        (frames_dir / f"{number:05d}{source_frame.suffix}").symlink_to(source_frame)
        used += int(rgb.exists())
    suffix = Path(paths[0]).suffix
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", f"{fps:g}",
                    "-i", str(frames_dir / f"%05d{suffix}"), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "22", "-movflags", "+faststart", str(args.out / "video.mp4")], check=True)

    # Відстань вебкамери до голови в одиницях переглядача. Колір від ракурсу навчений саме для неї:
    # переглядач рахує колір так, ніби камера стоїть на цій відстані в тому ж напрямку, - інакше при
    # наближенні кути до гаусіан ширші, ніж у навчанні, і колір екстраполює (сині відблиски на окулярах).
    flame_scale = float(model.flame_scale)
    distances = []
    for cam in cams[:: max(1, len(cams) // 50)]:
        shift = cam.translation_code[0].cpu().numpy() if cam.translation_code is not None else np.zeros(3)
        flame_point = cam.camera_center.cpu().numpy() / flame_scale - shift
        distances.append(float(np.linalg.norm(s * flame_point - offset)))
    camera_distance = float(np.median(distances))

    looked = int(sum(inside_all))
    switches = sum(1 for a, b in zip(inside_all, inside_all[1:]) if a != b)
    meta = {
        "формат": 4,  # 4: + міміка (expr.bin); 3: колір від ракурсу (база + W); 2: статичний колір u8
        "точок": int(count),
        "кадрів": len(cams),
        "кадрів на секунду": fps,
        "суглобів": 6,
        "масштаб": s,
        "відстань камери": round(camera_distance, 4),
        "довірений кут голови, °": round(trusted, 1),
        "домальовано, %": round(100 * unseen_share, 1),
        "колір із рендеру, %": round(100 * coverage, 1),
        "відео": "video.mp4",
        # номер кадру витягу для кожного кадру сцени: за ним сервіс знаходить момент зустрічі
        # (відсів кадрів без обличчя робить ряд непослідовним, тож рахувати від нуля не можна)
        "кадр джерела": [int(Path(p).stem) for p in paths],
        "міміка": {
            "компонент": int(basis.shape[0]),
            "ширина текстури": TEXTURE_WIDTH,
            "варіація виразу, %": round(100 * energy, 1),
            # на кадр: K коефіцієнтів головних компонент + 2 повіки
            "коефіцієнти": np.round(np.concatenate([coefficients, eyelids], axis=1), 4).tolist(),
        },
        "незамасковані кадри, %": round(100 * used / max(len(paths), 1), 1),
        "погляд очей": {"джерело": "MediaPipe eyeLook*", "кадрів": measured,
                        "з трекінгу FLAME": len(turns) - measured},
        "екран": {"відстань": round(plane_z, 4), "від очей": SCREEN_FROM_EYES,
                  "ширина": round(SCREEN_SIZE[0], 4), "висота": round(SCREEN_SIZE[1], 4),
                  # екран стоїть там, де була камера, і повернутий разом зі сценою
                  "центр": np.round(screen_centre, 5).tolist(),
                  "праворуч": np.round(upright @ np.array([1.0, 0.0, 0.0]), 5).tolist(),
                  "вгору": np.round(upright @ np.array([0.0, 1.0, 0.0]), 5).tolist()},
        "кут камери, °": round(float(np.degrees(np.arccos(np.clip((np.trace(upright) - 1) / 2, -1, 1)))), 1),
        "центр екрана від камери, см": [round(100 * screen_shift[0], 1), round(100 * screen_shift[1], 1)],
        "прибраний згин шиї, °": round(float(np.degrees(np.arccos(np.clip((np.trace(neck_mean) - 1) / 2, -1, 1)))), 1),
        "очі": np.asarray(eyes_all, np.float32).round(5).tolist(),
        "погляд": np.asarray(looks, np.float32).round(5).tolist(),
        "влучання": np.asarray(hits, np.float32).round(5).tolist(),
        "в екран": [bool(value) for value in inside_all],
        "дивився в екран, %": round(100 * looked / max(len(cams), 1), 1),
        "відводив погляд, разів": switches // 2,
    }
    (args.out / "scene.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print("SCENE_OK", json.dumps({key: meta[key] for key in
                                  ("точок", "кадрів", "кадрів на секунду", "колір із рендеру, %",
                                   "незамасковані кадри, %", "дивився в екран, %")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
