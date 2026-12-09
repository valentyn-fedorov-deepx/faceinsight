"""Колір гаусіан для браузерного переглядача: дистиляція рендеру HRAvatar у колір, що залежить від ракурсу.

Чому не просто колір із рендеру. HRAvatar освітлює кожен піксель окремо (PBR по G-буферу), а
переглядач уміє лише альфа-суміш кольорів гаусіан. Виміряно на відкладених кадрах і кутах
(quality_lab.py, зустріч 08.10): запікання кольору з рендеру - 23.7 дБ схожості з рендером моделі,
статичний колір, підібраний градієнтним спуском, - 28.2 дБ, а колір від ракурсу - 38.3 дБ.

Колір від ракурсу: c = sigmoid(база + W · d), де d - напрямок від камери до гаусіани в системі
координат голови (через поворот суглобів). Світло й камера нерухомі у світі, а голова повертається,
тож те, як ділянка освітлена, залежить саме від її розвороту до камери - це W і описує (12 чисел на
гаусіану, еквівалент сферичних гармонік першого порядку). Растеризатор диференційований, тому
базу й W підбираємо так, щоб наша суміш збігалась із рендером моделі з різних кадрів і поворотів.
"""
from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F

TRAIN_YAWS = (0, 15, -15, 30, -30, 45, -45, 60, -60, 75, -75)  # кандидати; беремо лише довірені
TRAIN_PITCHES = (8, -8)                       # невеликі кивки - щоб погляд згори/знизу мав опору
TRUST_MARGIN = 20.0                           # наскільки далі за побачений кут ще довіряємо моделі, градусів
SIGNAL_SHARE = 0.02                           # частка медіанного сигналу, нижче якої колір вважаємо не навченим
VIEW_LIMIT = 1.5                              # межа внеску ракурсу в логіт кольору (м'яка, через tanh)
DISTIL_FRAMES = 64                            # справжніх кадрів-цілей для дистиляції
SLOPE_PENALTY = 1e-4                          # штраф на W: залежність від ракурсу - для світла, не для вигадок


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

    def __call__(self, item: dict, colour: torch.Tensor) -> torch.Tensor:
        channels = torch.cat([colour, torch.zeros((colour.shape[0], 7), device=colour.device)], dim=1).clone()
        channels[:, 8] = 1.0
        out, _ = self.raster(means3D=item["means"], means2D=torch.zeros_like(item["means"]), shs=None,
                             colors_precomp=channels, opacities=item["opacity"], scales=item["scales"],
                             rotations=item["rotations"], cov3D_precomp=None)
        return out[:3]


@torch.no_grad()
def capture(driver, model, cam, yaw: float = 0.0, pitch: float = 0.0, face: dict | None = None) -> dict:
    """Рендер моделі (ціль) і поза гаусіан - з тими параметрами, з якими голову показує переглядач:
    поза з трекінгу, міміка й щелепа з SMIRK (face), а без неї - нейтральний вираз і щелепа з трекінгу."""
    neck = None if (yaw == 0 and pitch == 0) else torch.tensor([[math.radians(pitch), math.radians(yaw), 0.0]])
    if face:
        out = driver.render(cam, expression=face["expression"], jaw=face["jaw"], eyelids=face["eyelids"], neck=neck)
    else:
        out = driver.render(cam, jaw=cam.full_pose_code[:, 6:9].clone(), neck=neck)
    device = model.get_xyz.device
    return {
        "target": out["render"].clamp(0, 1).detach(),
        "alpha": out["alpha"].detach(),
        "means": model.get_deform_xyz.detach().clone(),
        "scales": model.get_deform_scaling.detach().clone(),
        "rotations": model.get_deform_rotation.detach().clone(),
        "opacity": model.get_deform_opacity.detach().clone(),
        "joint": model.d_deform_rotation_xyzw.detach().clone(),  # поворот суглобів гаусіани, xyzw
        "campos": cam.camera_center.to(device).detach().clone(),
        "depth": out["depth"].detach(),
    }


@torch.no_grad()
def visible_mask(item: dict, cam) -> torch.Tensor:
    """Які гаусіани лежать на видимій поверхні цього кадру: проєкція в кадр + збіг із картою глибин."""
    xyz = item["means"]
    homo = torch.cat([xyz, torch.ones_like(xyz[:, :1])], dim=1)
    view = homo @ cam.world_view_transform.to(xyz.device)
    proj = homo @ cam.full_proj_transform.to(xyz.device)
    ndc = proj[:, :3] / proj[:, 3:4].clamp(min=1e-6)
    height, width = item["alpha"].shape[1:]
    u = (((ndc[:, 0] + 1) * width - 1) / 2).round().long()
    v = (((ndc[:, 1] + 1) * height - 1) / 2).round().long()
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height) & (view[:, 2] > 0)
    depth = item.get("depth")
    if depth is None:
        return inside & (item["alpha"][0, v.clamp(0, height - 1), u.clamp(0, width - 1)] > 0.5)
    surface = depth[0, v.clamp(0, height - 1), u.clamp(0, width - 1)]
    return inside & (surface > 0) & ((view[:, 2] - surface).abs() < 0.025 * surface.clamp(min=1e-3))


@torch.no_grad()
def inpaint_unseen(rest: torch.Tensor, base: torch.Tensor, slope: torch.Tensor, seen: torch.Tensor,
                   neighbours: int = 24) -> tuple:
    """Невидимим гаусіанам - середній колір k найближчих побачених (у позі спокою), без ракурсу."""
    unseen = torch.nonzero(~seen).squeeze(-1)
    known = torch.nonzero(seen).squeeze(-1)
    if unseen.numel() == 0 or known.numel() < neighbours:
        return base, slope
    colour = torch.sigmoid(base[known])
    points = rest[known]
    base, slope = base.clone(), slope.clone()
    for chunk in unseen.split(1024):
        distance, nearest = torch.cdist(rest[chunk], points).topk(neighbours, largest=False)
        weight = 1.0 / distance.clamp(min=1e-4)
        mixed = (colour[nearest] * weight[..., None]).sum(dim=1) / weight.sum(dim=1, keepdim=True)
        base[chunk] = torch.logit(mixed.clamp(0.02, 0.98))
        slope[chunk] = 0.0
    return base, slope


def local_view(item: dict) -> torch.Tensor:
    """Напрямок від камери до гаусіани в системі координат голови (поворот на спряжений кватерніон)."""
    direction = F.normalize(item["means"] - item["campos"][None], dim=1)
    xyz, w = -item["joint"][:, :3], item["joint"][:, 3:4]
    t = 2 * torch.cross(xyz, direction, dim=1)
    return direction + w * t + torch.cross(xyz, t, dim=1)


class ViewColour(torch.nn.Module):
    """c = sigmoid(база + W · d)."""

    def __init__(self, start: torch.Tensor):
        super().__init__()
        self.base = torch.nn.Parameter(torch.logit(start.clamp(0.02, 0.98)))
        self.slope = torch.nn.Parameter(torch.zeros(start.shape[0], 3, 3, device=start.device))

    def forward(self, direction: torch.Tensor) -> torch.Tensor:
        # м'яка межа: у межах побаченого ракурс працює майже лінійно, а за ними не «вибухає»
        view = torch.einsum("nij,nj->ni", self.slope, direction)
        return torch.sigmoid(self.base + VIEW_LIMIT * torch.tanh(view / VIEW_LIMIT))


def trusted_yaws(cams: list) -> tuple:
    """Кути повороту голови, яким можна вірити: ті, що були в записі, плюс невеликий запас.

    Кут - з трекінгу (глобальний поворот + шия), 95-й перцентиль модуля: поодинокі ривки не рахуються."""
    import numpy as np
    yaw = np.abs([math.degrees(float(c.full_pose_code[0, 1]) + float(c.full_pose_code[0, 4])) for c in cams])
    limit = float(np.percentile(yaw, 95)) + TRUST_MARGIN
    chosen = tuple(y for y in TRAIN_YAWS if abs(y) <= limit)
    return chosen, limit


def distil(driver, model, cams: list, start: torch.Tensor, frames: int = DISTIL_FRAMES, steps: int = 4000,
           log=print, faces: list | None = None, yaws: tuple | None = None) -> tuple:
    """Підбирає колір від ракурсу під рендер моделі. Повертає (база-логіти N×3, W N×3×3).

    faces - міміка SMIRK по кадрах: цілі тоді з тим самим виразом, що покаже переглядач, і рот із
    зубами при розмові отримує свій колір, а не колір закритого рота."""
    device = model.get_xyz.device
    ids = sorted(set(torch.linspace(0, len(cams) - 1, frames).round().long().tolist()))
    started = time.time()
    # Лише справжні пози з запису (yaws=None): штучні повороти голови - екстраполяція моделі, і на
    # людині, що не крутила головою, вони вже під 15° дають шум. yaws - лише для лабораторних порівнянь.
    views = [(0.0, 0.0)] + ([(y, 0.0) for y in yaws if y] if yaws else [])
    targets = [(cam_id, capture(driver, model, cams[cam_id], yaw, pitch, faces[cam_id] if faces else None))
               for cam_id in ids for yaw, pitch in views]
    rasters = {cam_id: Rasterizer(cams[cam_id], device) for cam_id in ids}
    log(f"   дистиляція кольору: {len(targets)} цілей за {time.time() - started:.0f} с")
    seen = torch.zeros(start.shape[0], dtype=torch.bool, device=device)
    for cam_id, item in targets:
        seen |= visible_mask(item, cams[cam_id])

    colour = ViewColour(start)
    optimiser = torch.optim.Adam(colour.parameters(), lr=0.03)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, steps, eta_min=0.003)
    order = torch.randperm(steps) % len(targets)
    started = time.time()
    signal = torch.zeros(start.shape[0], device=device)  # скільки навчального сигналу отримала кожна гаусіана
    for iteration in range(steps):
        cam_id, item = targets[int(order[iteration])]
        pred = rasters[cam_id](item, colour(local_view(item)))
        mask = (item["alpha"] > 0.05).expand_as(pred)
        # невеличкий штраф на W: залежність від ракурсу має пояснювати світло, а не вигадувати
        # кольори для напрямків, яких ціль не бачила (наприклад, потилиця)
        loss = (pred - item["target"]).abs()[mask].mean() + SLOPE_PENALTY * colour.slope.pow(2).mean()
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        signal += colour.base.grad.detach().abs().sum(dim=1)
        optimiser.step()
        schedule.step()
    log(f"   дистиляція кольору: {steps} кроків за {time.time() - started:.0f} с")
    # навчений колір - той, що отримав помітний сигнал; поріг - від медіани серед тих, хто його мав взагалі
    active = signal[signal > 0]
    threshold = SIGNAL_SHARE * (active.median() if active.numel() else torch.tensor(0.0, device=device))
    seen &= signal > threshold
    del targets, rasters
    torch.cuda.empty_cache()
    return colour.base.detach(), colour.slope.detach(), seen
