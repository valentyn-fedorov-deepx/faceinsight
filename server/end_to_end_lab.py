"""Наскрізна якість 3D-переглядача: те, що бачить користувач, проти справжнього кадру запису.

Три рівні на тих самих відкладених кадрах (їх не бачила дистиляція кольору):
  стеля   - повна модель HRAvatar (міміка SMIRK, PBR-освітлення) - краще переглядач не стане;
  було    - переглядач до сьогодні: нейтральне обличчя + колір, запечений із рендеру;
  стало   - міміка SMIRK + колір від ракурсу, підібраний дистиляцією.
Наш колір растеризуємо тим самим CUDA-растеризатором, що й HRAvatar, тож різниця - лише в кольорі
й геометрії міміки, а не в рушії. PSNR рахуємо лише в масці голови.

Запуск: python end_to_end_lab.py --model <тека моделі> [--slope-penalty 1e-4]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PIPELINE = Path("/mnt/g/face_diploma/pipeline")
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))
SERVER = Path(__file__).resolve().parent
if str(SERVER) not in sys.path:
    sys.path.insert(0, str(SERVER))


def psnr(a, b, mask):
    return float(-10 * torch.log10(((a - b) ** 2)[:, mask].mean().clamp(min=1e-10)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--eval-frames", type=int, default=16)
    ap.add_argument("--slope-penalty", type=float, default=None)
    args = ap.parse_args()

    from hravatar_drive import HRAvatarDriver
    import export_scene
    import splat_colour
    if args.slope_penalty is not None:
        splat_colour.SLOPE_PENALTY = args.slope_penalty

    torch.manual_seed(0)
    driver = HRAvatarDriver(str(args.model), split="train")
    model = driver.gaussians
    cams = list(driver.dataset.cam_params_list)
    count = len(cams)

    # міміка для кадрів дистиляції (ті самі 24, що бере експорт) і для оцінки (між ними)
    train_ids = sorted(set(torch.linspace(0, count - 1, 24).round().long().tolist()))
    step = max(1, count // (args.eval_frames + 1))
    eval_ids = [i for i in range(step // 2, count, step) if i not in train_ids][:args.eval_frames]
    faces = {}
    for i in train_ids + eval_ids:
        params = driver.smirk_params(driver.dataset[i].warped_image)
        faces[i] = {"expression": params["expression"], "jaw": params["jaw"], "eyelids": params["eyelids"]}

    frontal = min(range(count), key=lambda i: abs(float(cams[i].full_pose_code[0, 1]))
                  + abs(float(cams[i].full_pose_code[0, 4])))
    albedo = model.get_albedo.detach().clamp(0, 1)
    baked, _ = export_scene.bake_colours(driver, model, cams[frontal], albedo)
    face_list = [faces.get(i) for i in range(count)]
    base, slope = splat_colour.distil(driver, model, cams, baked, faces=face_list, log=lambda *_: None)
    colour = splat_colour.ViewColour(baked)
    colour.base.data, colour.slope.data = base, slope

    scores = {"стеля: повна модель": [], "було: нейтральне + запікання": [], "стало: міміка + колір від ракурсу": []}
    with torch.no_grad():
        for i in eval_ids:
            item = driver.dataset[i]
            real = item.original_image.cuda().clamp(0, 1)
            mask = item.gt_alpha_mask.cuda()[0] > 0.5
            face = faces[i]
            full = driver.render(cams[i], expression=face["expression"], jaw=face["jaw"],
                                 eyelids=face["eyelids"])["render"].clamp(0, 1)
            scores["стеля: повна модель"].append(psnr(full, real, mask))
            raster = splat_colour.Rasterizer(cams[i], model.get_xyz.device)
            old = splat_colour.capture(driver, model, cams[i])            # нейтральне обличчя
            scores["було: нейтральне + запікання"].append(psnr(raster(old, baked), real, mask))
            new = splat_colour.capture(driver, model, cams[i], face=face)  # міміка SMIRK
            scores["стало: міміка + колір від ракурсу"].append(
                psnr(raster(new, colour(splat_colour.local_view(new))), real, mask))
    report = {key: round(float(np.mean(values)), 2) for key, values in scores.items()}
    report["кадрів оцінки"] = len(eval_ids)
    print("E2E_OK", json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
