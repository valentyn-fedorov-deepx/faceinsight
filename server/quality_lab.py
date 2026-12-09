"""Лабораторія якості 3D-переглядача: наскільки гаусіани з простим кольором повторюють рендер моделі.

HRAvatar рендерить у два кроки: растеризує альбедо/нормалі/шорсткість у G-буфер, а потім рахує PBR-
освітлення для кожного пікселя. Переглядач у браузері так не вміє - у нього на гаусіану один колір.
Тут ми міряємо, скільки це коштує, і пробуємо найкращий колір не вгадувати, а **підібрати**:
растеризатор диференційований, тож колір кожної гаусіани оптимізуємо градієнтним спуском так, щоб
проста альфа-суміш збігалась із справжнім рендером моделі з різних кадрів і поворотів голови.

Чесність вимірювання: оцінка - на кадрах і поворотах, яких оптимізація не бачила.

Запуск: python quality_lab.py --model <тека моделі> [--steps 1500] [--out <тека звіту>]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from copy import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PIPELINE = Path("/mnt/g/face_diploma/pipeline")
if str(PIPELINE) not in sys.path:
    sys.path.insert(0, str(PIPELINE))
SERVER = Path(__file__).resolve().parent
if str(SERVER) not in sys.path:
    sys.path.insert(0, str(SERVER))

TRAIN_YAWS = (0, 30, -30, 55, -55)   # повороти шиї для цілей оптимізації
EVAL_YAWS = (0, 42, -42)             # для оцінки - проміжні кути, яких оптимізація не бачила


def psnr(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    diff = (a - b) ** 2
    if mask is not None:
        diff = diff[:, mask]
    return float(-10 * torch.log10(diff.mean().clamp(min=1e-10)))


class Rasterizer:
    """Та сама растеризація, що в HRAvatar, але з нашим кольором замість G-буфера."""

    def __init__(self, cam, device):
        from diff_gaussian_rasterization_c10 import GaussianRasterizationSettings, GaussianRasterizer
        settings = GaussianRasterizationSettings(
            image_height=int(cam.image_height), image_width=int(cam.image_width),
            tanfovx=math.tan(cam.FoVx * 0.5), tanfovy=math.tan(cam.FoVy * 0.5),
            bg=torch.zeros(10, device=device), scale_modifier=1.0,
            viewmatrix=cam.world_view_transform.to(device), projmatrix=cam.full_proj_transform.to(device),
            sh_degree=0, campos=cam.camera_center.to(device), prefiltered=False, debug=False)
        self.raster = GaussianRasterizer(raster_settings=settings)

    def __call__(self, geometry: dict, colour: torch.Tensor) -> torch.Tensor:
        count = colour.shape[0]
        channels = torch.zeros((count, 10), device=colour.device)
        channels = torch.cat([colour, channels[:, 3:]], dim=1)
        channels = channels.clone()
        channels[:, 8] = 1.0  # канал альфи - для контролю покриття
        means2d = torch.zeros_like(geometry["means"], requires_grad=False)
        out, _ = self.raster(means3D=geometry["means"], means2D=means2d, shs=None, colors_precomp=channels,
                             opacities=geometry["opacity"], scales=geometry["scales"],
                             rotations=geometry["rotations"], cov3D_precomp=None)
        return out[:3]


@torch.no_grad()
def capture(driver, model, cam, yaw: float, jaw: torch.Tensor) -> dict:
    """Рендер моделі (ціль) + поза гаусіан для нашої растеризації - з тими самими параметрами,
    з якими голову показує переглядач: поза з трекінгу, нейтральний вираз, щелепа з трекінгу."""
    neck = None if yaw == 0 else torch.tensor([[0.0, math.radians(yaw), 0.0]])
    out = driver.render(cam, jaw=jaw, neck=neck)
    return {
        "target": out["render"].clamp(0, 1).detach(),
        "alpha": out["alpha"].detach(),
        "means": model.get_deform_xyz.detach().clone(),
        "scales": model.get_deform_scaling.detach().clone(),
        "rotations": model.get_deform_rotation.detach().clone(),
        "opacity": model.get_deform_opacity.detach().clone(),
        # поворот суглобів для кожної гаусіани (xyzw): переводить напрямок камери в систему голови
        "joint": model.d_deform_rotation_xyzw.detach().clone(),
        "campos": cam.camera_center.to(model.get_xyz.device).detach().clone(),
    }


def local_view(item: dict) -> torch.Tensor:
    """Напрямок від камери до гаусіани в системі координат голови (через поворот суглобів).

    Світло й камера нерухомі у світі, а голова повертається - тож колір ділянки залежить від того,
    як вона зараз розвернута до камери. Це й описує напрямок погляду в системі голови."""
    direction = F.normalize(item["means"] - item["campos"][None], dim=1)
    q = item["joint"]  # x, y, z, w
    xyz, w = q[:, :3], q[:, 3:4]
    # поворот на спряжений кватерніон: v' = v - 2w(q x v) + 2 q x (q x v), з q -> -q
    t = 2 * torch.cross(-xyz, direction, dim=1)
    return direction + w * t + torch.cross(-xyz, t, dim=1)


class ViewColour(torch.nn.Module):
    """Колір = sigmoid(база + W · напрямок): лінійна залежність від ракурсу (як SH першого порядку)."""

    def __init__(self, start: torch.Tensor):
        super().__init__()
        self.base = torch.nn.Parameter(torch.logit(start.clamp(0.02, 0.98)))
        self.slope = torch.nn.Parameter(torch.zeros(start.shape[0], 3, 3, device=start.device))

    def forward(self, direction: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.base + torch.einsum("nij,nj->ni", self.slope, direction))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--train-frames", type=int, default=24)
    ap.add_argument("--eval-frames", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    from hravatar_drive import HRAvatarDriver  # noqa: E402
    import export_scene

    torch.manual_seed(0)
    driver = HRAvatarDriver(str(args.model), split="train")
    model = driver.gaussians
    device = model.get_xyz.device
    cams = list(driver.dataset.cam_params_list)
    count = len(cams)
    # кадри для оптимізації й для оцінки не перетинаються: оцінка - посередині між навчальними
    train_ids = np.linspace(0, count - 1, args.train_frames).round().astype(int).tolist()
    step = max(1, count // (args.eval_frames + 1))
    eval_ids = [i for i in range(step // 2, count, step) if i not in train_ids][:args.eval_frames]

    started = time.time()
    jaw_of = lambda cam: cam.full_pose_code[:, 6:9].clone()
    train = [(cam_id, yaw, capture(driver, model, cams[cam_id], yaw, jaw_of(cams[cam_id])))
             for cam_id in train_ids for yaw in TRAIN_YAWS]
    evals = [(cam_id, yaw, capture(driver, model, cams[cam_id], yaw, jaw_of(cams[cam_id])))
             for cam_id in eval_ids for yaw in EVAL_YAWS]
    print(f"цілей: {len(train)} для підбору, {len(evals)} для оцінки ({time.time() - started:.0f} с)", flush=True)

    # 1. Нинішній колір переглядача: «запікання» з рендеру
    frontal = min(range(count), key=lambda i: abs(float(cams[i].full_pose_code[0, 1]))
                  + abs(float(cams[i].full_pose_code[0, 4])))
    albedo = model.get_albedo.detach().clamp(0, 1)
    baked, _ = export_scene.bake_colours(driver, model, cams[frontal], albedo)

    def evaluate(colour) -> dict:
        scores = {yaw: [] for yaw in EVAL_YAWS}
        with torch.no_grad():
            for cam_id, yaw, item in evals:
                tint = colour(local_view(item)) if callable(colour) else colour
                pred = Rasterizer(cams[cam_id], device)(item, tint)
                mask = item["alpha"][0] > 0.05  # лише там, де є голова - фон однаковий і роздуває PSNR
                scores[yaw].append(psnr(pred, item["target"], mask))
        result = {f"{yaw:+d}°": round(float(np.mean(values)), 2) for yaw, values in scores.items()}
        result["усього"] = round(float(np.mean([v for values in scores.values() for v in values])), 2)
        return result

    report = {"модель": args.model.name, "гаусіан": int(albedo.shape[0]),
              "кадрів підбору": len(train_ids), "кадрів оцінки": len(eval_ids)}
    report["альбедо як є"] = evaluate(albedo)
    report["запікання (зараз)"] = evaluate(baked)
    print("альбедо:", report["альбедо як є"], flush=True)
    print("запікання:", report["запікання (зараз)"], flush=True)

    # 2. Дистиляція: L1 між нашою альфа-сумішшю й рендером моделі, лише по голові
    rasters = {cam_id: Rasterizer(cams[cam_id], device) for cam_id in set(train_ids)}

    def distil(module: torch.nn.Module, colour_of, label: str):
        optimiser = torch.optim.Adam(module.parameters(), lr=0.03)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, args.steps, eta_min=0.003)
        started = time.time()
        order = torch.randperm(args.steps) % len(train)
        for iteration in range(args.steps):
            cam_id, yaw, item = train[int(order[iteration])]
            pred = rasters[cam_id](item, colour_of(item))
            mask = (item["alpha"] > 0.05).expand_as(pred)
            loss = (pred - item["target"]).abs()[mask].mean()
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            schedule.step()
        report[f"час: {label}, с"] = round(time.time() - started, 1)

    class Static(torch.nn.Module):
        def __init__(self, start):
            super().__init__()
            self.base = torch.nn.Parameter(torch.logit(start.clamp(0.02, 0.98)))

    static = Static(baked)
    distil(static, lambda item: torch.sigmoid(static.base), "статичний колір")
    distilled = torch.sigmoid(static.base).detach()
    report["дистиляція: статичний колір"] = evaluate(distilled)
    print("статичний колір:", report["дистиляція: статичний колір"], flush=True)

    view = ViewColour(baked)
    distil(view, lambda item: view(local_view(item)), "колір від ракурсу")
    report["дистиляція: колір від ракурсу"] = evaluate(view)
    print("колір від ракурсу:", report["дистиляція: колір від ракурсу"], flush=True)

    # 3. Картинка для очей: ціль / запікання / дистиляція на одному відкладеному кадрі під кутом
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        cam_id, yaw, item = next((e for e in evals if e[1] != 0), evals[0])
        with torch.no_grad():
            raster = Rasterizer(cams[cam_id], device)
            rows = [item["target"], raster(item, baked), raster(item, distilled),
                    raster(item, view(local_view(item)))]
        strip = torch.cat([r.clamp(0, 1) for r in rows], dim=2).permute(1, 2, 0).cpu().numpy()
        from PIL import Image
        Image.fromarray((strip * 255).round().astype(np.uint8)).save(args.out / "порівняння.png")
        np.save(args.out / "distilled.npy", distilled.cpu().numpy())
        np.savez(args.out / "view_colour.npz", base=view.base.detach().cpu().numpy(),
                 slope=view.slope.detach().cpu().numpy())
        (args.out / "звіт.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("LAB_OK", json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
