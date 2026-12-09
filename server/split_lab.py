"""Скільки кадрів відкладати на тест для аватара із зустрічі.

Переглядач показує всю розмову, тож кожен кадр, якого модель не бачила, - кадр гіршої якості на екрані.
Порівнюємо дві моделі з одного запису: A (останні 60 кадрів на тест, як було) і B (останні N, як стало).
Якість рахуємо повною моделлю (міміка SMIRK) проти справжнього кадру, окремо по ділянках:
  спільна     - обидві моделі вчились на цих кадрах;
  виграш B    - A їх не бачила, B бачила (саме тут різниця для користувача);
  нові обом   - кінець запису, якого не бачила жодна (чесна перевірка, що B не гірша на невідомому).

Запуск: python split_lab.py --a <модель A> --a-test 60 --b <модель B> --b-test 10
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


def psnr(a, b, mask):
    return float(-10 * torch.log10(((a - b) ** 2)[:, mask].mean().clamp(min=1e-10)))


@torch.no_grad()
def scores_for(model_path: Path) -> list:
    """PSNR повної моделі проти справжнього кадру для кожного кадру запису (навчальні + тестові)."""
    from hravatar_drive import HRAvatarDriver
    from scene.data_loader import TrackedData
    driver = HRAvatarDriver(str(model_path), split="train")
    test = TrackedData(driver.args.source_path, driver.args, split="test", pre_load=False)
    result = []
    for source, offset in ((driver.dataset, 0), (test, len(driver.dataset))):
        for index in range(len(source)):
            item = source[index]
            params = driver.smirk_params(item.warped_image)
            out = driver.render(item, expression=params["expression"], jaw=params["jaw"],
                                eyelids=params["eyelids"])["render"].clamp(0, 1)
            real = item.original_image.cuda().clamp(0, 1)
            mask = item.gt_alpha_mask.cuda()[0] > 0.5
            result.append(psnr(out, real, mask))
    del driver
    torch.cuda.empty_cache()
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--a-test", type=int, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--b-test", type=int, required=True)
    args = ap.parse_args()

    a, b = scores_for(args.a), scores_for(args.b)
    total = min(len(a), len(b))
    a, b = np.asarray(a[:total]), np.asarray(b[:total])
    regions = {
        "спільна (обидві вчились)": slice(0, total - args.a_test),
        "виграш B (A не бачила, B бачила)": slice(total - args.a_test, total - args.b_test),
        "нові обом (кінець запису)": slice(total - args.b_test, total),
        "увесь запис (те, що показує переглядач)": slice(0, total),
    }
    report = {"кадрів": total}
    for name, region in regions.items():
        report[name] = {"A": round(float(a[region].mean()), 2), "B": round(float(b[region].mean()), 2),
                        "кадрів": int(len(a[region]))}
    print("SPLIT_OK", json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
