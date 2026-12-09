"""Скільки коштує застигле обличчя: рендер моделі з мімікою (SMIRK) і без - проти справжнього кадру.

Переглядач зараз показує нейтральний вираз і лише щелепу з трекінгу. Якщо різниця з реальним кадром
між «з мімікою» і «без» велика - міміку в 3D варто везти; якщо мала - ні.
Додатково міряємо, скільки головних компонент виразу (PCA по кадрах запису) досить, щоб її відтворити.

Запуск: python expression_lab.py --model <тека моделі> [--frames 40]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

PIPELINE = Path("/mnt/g/face_diploma/pipeline")
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))


def psnr(a, b, mask):
    diff = ((a - b) ** 2)[:, mask]
    return float(-10 * torch.log10(diff.mean().clamp(min=1e-10)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--frames", type=int, default=40)
    args = ap.parse_args()

    from hravatar_drive import HRAvatarDriver
    driver = HRAvatarDriver(str(args.model), split="train")
    count = len(driver.dataset)
    ids = np.linspace(0, count - 1, args.frames).round().astype(int).tolist()

    started = time.time()
    with_expr, without, codes = [], [], []
    for i in ids:
        item = driver.dataset[i]
        cam = driver.camera(i)
        real = item.original_image.cuda().clamp(0, 1)
        mask = item.gt_alpha_mask.cuda()[0] > 0.5 if getattr(item, "gt_alpha_mask", None) is not None \
            else real.sum(dim=0) > 0.02
        params = driver.smirk_params(item.warped_image)
        full = driver.render(cam, expression=params["expression"], jaw=params["jaw"],
                             eyelids=params["eyelids"])["render"].clamp(0, 1)
        neutral = driver.render(cam, jaw=cam.full_pose_code[:, 6:9].clone())["render"].clamp(0, 1)
        with_expr.append(psnr(full, real, mask))
        without.append(psnr(neutral, real, mask))
        codes.append(torch.cat([params["expression"][0], params["eyelids"][0], params["jaw"][0]]).numpy())
    seconds = (time.time() - started) / len(ids)

    codes = np.asarray(codes)
    expr = codes[:, :-5]
    centred = expr - expr.mean(axis=0)
    _, singular, _ = np.linalg.svd(centred, full_matrices=False)
    energy = np.cumsum(singular ** 2) / max(np.sum(singular ** 2), 1e-12)
    report = {
        "кадрів": len(ids),
        "PSNR з мімікою (повна модель)": round(float(np.mean(with_expr)), 2),
        "PSNR без міміки (як зараз у 3D)": round(float(np.mean(without)), 2),
        "виграш від міміки, дБ": round(float(np.mean(with_expr) - np.mean(without)), 2),
        "компонент для 90% / 95% / 99% варіації виразу": [int(np.searchsorted(energy, q) + 1) for q in (0.9, 0.95, 0.99)],
        "вимірів виразу": int(expr.shape[1]),
        "с на кадр (зображення + SMIRK + 2 рендери)": round(seconds, 3),
    }
    print("EXPR_OK", json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
