"""Монтаж демо FaceInsight із записаних частин (record_demo.py -> rec/<частина>/tape.json + кадри).

Кадр 1920×1080: сторінка в рамці зверху, під нею смуга підписів із міткою розділу. Курсор і «хвилі» кліків
малюються за журналом справжніх рухів миші. Збірка 3D - прискорена вставка зі знімків панелі. На виході
H.264 30 к/с через ffmpeg (кадри - сирим RGB у stdin).
"""
import argparse
import bisect
import json
import math
import subprocess
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H, FPS = 1920, 1080, 30
PX, PY, PW, PH = 128, 18, 1664, 936          # де стоїть сторінка
BAND_TOP = PY + PH + 6                        # смуга підписів
SCALE = 1.5                                   # CSS-піксель -> піксель кадру запису
ROOT = Path(__file__).resolve().parent
FONTS = "C:/Windows/Fonts/"
BG_TOP, BG_BOTTOM = (9, 13, 24), (15, 22, 40)
ACCENT = (91, 140, 255)
TEXT = (232, 237, 247)
DIM = (150, 162, 186)
OK = (74, 222, 128)


@lru_cache(maxsize=None)
def font(name: str, size: int):
    return ImageFont.truetype(FONTS + {"regular": "segoeui.ttf", "semi": "seguisb.ttf", "bold": "segoeuib.ttf",
                                       "light": "segoeuil.ttf"}[name], size)


def gradient(top=BG_TOP, bottom=BG_BOTTOM) -> Image.Image:
    column = Image.new("RGB", (1, H))
    for y in range(H):
        k = y / (H - 1)
        column.putpixel((0, y), tuple(round(a + (b - a) * k) for a, b in zip(top, bottom)))
    return column.resize((W, H))


def rounded_mask(size, radius) -> Image.Image:
    mask = Image.new("L", size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, size[0] - 1, size[1] - 1), radius=radius, fill=255)
    return mask


def wrap(text: str, face, width: int) -> list:
    lines, line = [], ""
    for word in text.split():
        probe = f"{line} {word}".strip()
        if face.getlength(probe) <= width or not line:
            line = probe
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


# ---------------------------------------------------------------- фон кадру зі сторінкою

def page_backdrop() -> Image.Image:
    base = gradient()
    shadow = Image.new("L", (W, H), 0)
    ImageDraw.Draw(shadow).rounded_rectangle((PX - 2, PY + 8, PX + PW + 2, PY + PH + 14), radius=22, fill=170)
    shadow = shadow.filter(ImageFilter.GaussianBlur(18))
    base.paste(Image.new("RGB", (W, H), (0, 0, 0)), (0, 0), shadow)
    ImageDraw.Draw(base).rounded_rectangle((PX - 1, PY - 1, PX + PW, PY + PH), radius=19, outline=(42, 53, 80), width=2)
    return base


BACKDROP = None
PAGE_MASK = rounded_mask((PW, PH), 18)


# ---------------------------------------------------------------- запис

class Tape:
    def __init__(self, part: str):
        self.folder = ROOT / "rec" / part
        data = json.loads((self.folder / "tape.json").read_text(encoding="utf-8"))
        frames = sorted(data["frames"])
        self.stamps = [t for t, _ in frames]
        self.names = [name for _, name in frames]
        events = sorted(data["events"], key=lambda e: e["t"])
        self.pointer = [(e["t"], e["x"], e["y"]) for e in events if e["type"] in ("move", "click", "down", "up")]
        self.pointer_t = [p[0] for p in self.pointer]
        self.clicks = [(e["t"], e["x"], e["y"]) for e in events if e["type"] == "click"]
        self.marks = {}
        for event in events:
            if event["type"] == "mark":
                self.marks.setdefault(event["name"], event)
        self.stills = data.get("stills", [])

    def t(self, name: str, shift: float = 0.0) -> float:
        return self.marks[name]["t"] + shift

    def name_at(self, t: float) -> str:
        index = max(0, bisect.bisect_right(self.stamps, t) - 1)
        return self.names[index]

    def cursor(self, t: float):
        index = bisect.bisect_right(self.pointer_t, t) - 1
        if index < 0:
            return None
        t0, x0, y0 = self.pointer[index]
        if index + 1 < len(self.pointer):
            t1, x1, y1 = self.pointer[index + 1]
            if t1 - t0 < 0.2 and t1 > t0:
                k = (t - t0) / (t1 - t0)
                return x0 + (x1 - x0) * k, y0 + (y1 - y0) * k
        return x0, y0


@lru_cache(maxsize=6)
def page_image(folder: str, name: str) -> Image.Image:
    image = Image.open(Path(folder) / "frames" / name).convert("RGB")
    return image.resize((PW, PH), Image.BILINEAR)


CURSOR = [(0, 0), (0, 23), (6, 17.5), (10.5, 27), (14.5, 25.3), (10.2, 16), (17.5, 16)]


def draw_cursor(draw: ImageDraw.ImageDraw, x: float, y: float):
    size = 1.25
    points = [(x + px * size, y + py * size) for px, py in CURSOR]
    shadow = [(px + 2, py + 3) for px, py in points]
    draw.polygon(shadow, fill=(0, 0, 0, 90))
    draw.polygon(points, fill=(255, 255, 255, 255), outline=(10, 12, 18, 255), width=2)


def draw_ripples(draw, tape: Tape, t: float, to_screen):
    for when, x, y in tape.clicks:
        age = t - when
        if 0 <= age <= 0.55:
            k = age / 0.55
            sx, sy = to_screen(x, y)
            radius = 8 + 34 * k
            alpha = int(200 * (1 - k))
            draw.ellipse((sx - radius, sy - radius, sx + radius, sy + radius), outline=(*ACCENT, alpha), width=4)
            if age < 0.18:
                draw.ellipse((sx - 9, sy - 9, sx + 9, sy + 9), fill=(*ACCENT, 150))


# ---------------------------------------------------------------- смуга підписів

@lru_cache(maxsize=64)
def caption_layer(chapter: str, text: str) -> Image.Image:
    layer = Image.new("RGBA", (W, H - BAND_TOP), (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    tag_face = font("bold", 22)
    tag = chapter.upper()
    tag_w = int(tag_face.getlength(tag)) + 34
    band_h = H - BAND_TOP
    draw.rounded_rectangle((PX, band_h / 2 - 22, PX + tag_w, band_h / 2 + 22), radius=22,
                           fill=(*ACCENT, 46), outline=(*ACCENT, 160), width=2)
    draw.text((PX + 17, band_h / 2), tag, font=tag_face, fill=(*ACCENT, 255), anchor="lm")
    if text:
        face = font("semi", 31)
        left = PX + tag_w + 30
        lines = wrap(text, face, PX + PW - left)
        if len(lines) > 2:
            face = font("semi", 27)
            lines = wrap(text, face, PX + PW - left)
        step = face.size * 1.28
        top = band_h / 2 - step * len(lines) / 2 + step / 2
        for k, line in enumerate(lines):
            draw.text((left, top + k * step), line, font=face, fill=(*TEXT, 255), anchor="lm")
    return layer


def with_alpha(layer: Image.Image, alpha: float) -> Image.Image:
    if alpha >= 0.999:
        return layer
    faded = layer.copy()
    faded.putalpha(faded.getchannel("A").point(lambda v: int(v * alpha)))
    return faded


# ---------------------------------------------------------------- кліпи

class Clip:
    duration = 0.0
    fade_in = fade_out = 0.3

    def render(self, local: float) -> Image.Image:
        raise NotImplementedError


class Rec(Clip):
    """Відрізок запису [start, end] у часі запису, підписи - [(час_запису, текст)]."""

    def __init__(self, tape: Tape, start: float, end: float, chapter: str, captions: list, speed: float = 1.0,
                 fade_in=0.3, fade_out=0.3, hold: float = 0.0):
        self.tape, self.start, self.end, self.speed, self.hold = tape, start, end, speed, hold
        self.duration = (end - start) / speed + hold  # hold - стоп-кадр на початку, щоб встигли прочитати підпис
        self.chapter = chapter
        self.captions = sorted(captions)
        self.fade_in, self.fade_out = fade_in, fade_out

    def caption_at(self, t: float):
        times = [c[0] for c in self.captions]
        index = bisect.bisect_right(times, t) - 1
        if index < 0:
            return "", 1.0
        when, text = self.captions[index]
        nxt = self.captions[index + 1][0] if index + 1 < len(self.captions) else math.inf
        alpha = min(1.0, (t - when) / 0.25, (nxt - t) / 0.2 if nxt < math.inf else 1.0)
        return text, max(0.0, alpha)

    def render(self, local: float) -> Image.Image:
        t = self.start + max(0.0, local - self.hold) * self.speed
        frame = BACKDROP.copy()
        page = page_image(str(self.tape.folder), self.tape.name_at(t))
        frame.paste(page, (PX, PY), PAGE_MASK)
        overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        to_screen = lambda x, y: (PX + x * SCALE * PW / 1916, PY + y * SCALE * PH / 1080)  # noqa: E731
        draw_ripples(draw, self.tape, t, to_screen)
        position = self.tape.cursor(t)
        if position:
            draw_cursor(draw, *to_screen(*position))
        frame.paste(overlay, (0, 0), overlay)
        text, alpha = self.caption_at(t)
        layer = caption_layer(self.chapter, "")
        frame.paste(layer, (0, BAND_TOP), layer)
        if text:
            words = with_alpha(caption_layer(self.chapter, text), alpha)
            frame.paste(words, (0, BAND_TOP), words)
        return frame


class Card(Clip):
    def __init__(self, lines: list, duration: float, footer: str = ""):
        self.duration = duration
        self.fade_in = self.fade_out = 0.5
        self.image = self.build(lines, footer)

    @staticmethod
    def build(lines, footer) -> Image.Image:
        frame = gradient((8, 12, 22), (18, 27, 50))
        draw = ImageDraw.Draw(frame, "RGBA")
        # знак: око в колі - погляд + обличчя
        cx, cy = W // 2, 300
        draw.ellipse((cx - 64, cy - 64, cx + 64, cy + 64), outline=(*ACCENT, 255), width=6)
        draw.ellipse((cx - 22, cy - 22, cx + 22, cy + 22), fill=(*ACCENT, 255))
        draw.line((cx + 40, cy - 40, cx + 150, cy - 112), fill=(*OK, 220), width=5)
        draw.ellipse((cx + 140, cy - 122, cx + 160, cy - 102), fill=(*OK, 255))
        y = 430
        for size, style, colour, text in lines:
            face = font(style, size)
            for line in wrap(text, face, 1500):
                draw.text((W / 2, y), line, font=face, fill=colour, anchor="ma")
                y += size * 1.32
            y += size * 0.35
        if footer:
            draw.text((W / 2, H - 70), footer, font=font("regular", 24), fill=DIM, anchor="ma")
        return frame

    def render(self, local: float) -> Image.Image:
        return self.image.copy()


STAGE_GROUPS = [
    ("готую кадри: 4 кадри/с із дзвінка -> відео", {"у черзі", "конвертація", "збірка", "підготовка", "відсів"}),
    ("трекінг FLAME: поза голови, щелепа, очі, міміка", {"трекінг"}),
    ("навчання гаусіан (Gaussian Splatting)", {"навчання"}),
    ("метрики якості на відкладених кадрах", {"метрики"}),
    ("3D-сцена: колір з ракурсу, міміка, погляд", {"3D-сцена"}),
]


class Lapse(Clip):
    """Прискорена збірка: знімки панелі + етапи з реальним часом."""

    def __init__(self, tape: Tape, duration: float, chapter: str, subject: str = ""):
        self.tape, self.duration, self.chapter = tape, duration, chapter
        self.stills = [s for s in tape.stills if s.get("stage")]
        self.total = max(self.stills[-1]["elapsed"], 1.0)
        # коли почався кожен етап: точно - з логу збірки, інакше за першим знімком із ним (крок 15 с)
        self.started = {}
        if subject:
            self.started, self.total = stage_times(subject)
        for still in self.stills:
            stage = still["stage"].split(",")[0]
            for index, (_, names) in enumerate(STAGE_GROUPS):
                if stage in names and index not in self.started:
                    self.started[index] = still["elapsed"]
        self.background = gradient((8, 12, 22), (16, 24, 44))

    @lru_cache(maxsize=8)
    def panel(self, name: str) -> Image.Image:
        still = Image.open(self.tape.folder / "stills" / name).convert("RGB")
        crop = still.crop((1386, 0, 1916, 790))
        canvas = Image.new("RGB", crop.size, (14, 18, 30))
        canvas.paste(crop, (0, 0))
        return canvas

    def render(self, local: float) -> Image.Image:
        k = min(1.0, local / (self.duration * 0.9))
        elapsed = k * self.total
        index = max(0, bisect.bisect_right([s["elapsed"] for s in self.stills], elapsed) - 1)
        still = self.stills[index]
        stage = still["stage"].split(",")[0]
        if k >= 1.0:
            still, stage = self.stills[-1], self.stills[-1]["stage"].split(",")[0]
        frame = self.background.copy()
        draw = ImageDraw.Draw(frame, "RGBA")
        panel = self.panel(still["name"])
        px, py = W - panel.width - 150, 120
        shadow = Image.new("L", (W, H), 0)
        ImageDraw.Draw(shadow).rounded_rectangle((px - 6, py + 10, px + panel.width + 6, py + panel.height + 18),
                                                 radius=22, fill=160)
        frame.paste(Image.new("RGB", (W, H), (0, 0, 0)), (0, 0), shadow.filter(ImageFilter.GaussianBlur(16)))
        frame.paste(panel, (px, py), rounded_mask(panel.size, 16))
        draw = ImageDraw.Draw(frame, "RGBA")
        draw.rounded_rectangle((px - 1, py - 1, px + panel.width, py + panel.height), radius=17,
                               outline=(42, 53, 80, 255), width=2)
        left = 150
        draw.text((left, 120), "Сервер збирає 3D-аватар", font=font("bold", 58), fill=TEXT)
        draw.text((left, 200), "з кадрів цього ж дзвінка, на локальній GPU", font=font("regular", 30), fill=DIM)
        # етапи
        # етап у списку - за часом із логу (узгоджено з годинником), знімок панелі - найближчий за часом
        current = max((group for group, began in self.started.items() if began <= elapsed), default=0)
        done_all = k >= 1.0 and stage == "готово"
        y = 300
        for i, (label, _) in enumerate(STAGE_GROUPS):
            finished = done_all or (current is not None and i < current)
            active = (not done_all) and i == current
            colour = OK if finished else (ACCENT if active else (70, 82, 110))
            cy = y + 22
            if finished:
                draw.ellipse((left, cy - 15, left + 30, cy + 15), fill=(*OK, 50), outline=(*OK, 255), width=3)
                draw.line((left + 8, cy, left + 13, cy + 6, left + 23, cy - 7), fill=(*OK, 255), width=4)
            elif active:
                pulse = 0.5 + 0.5 * math.sin(local * 6)
                draw.ellipse((left - 4, cy - 19, left + 34, cy + 19), outline=(*ACCENT, int(80 + 120 * pulse)), width=3)
                draw.ellipse((left + 7, cy - 8, left + 23, cy + 8), fill=(*ACCENT, 255))
            else:
                draw.ellipse((left, cy - 15, left + 30, cy + 15), outline=(*colour, 255), width=3)
            draw.text((left + 52, cy), label, font=font("semi" if active else "regular", 30),
                      fill=TEXT if (active or finished) else (110, 122, 150), anchor="lm")
            if i in self.started and (finished or active):
                minute, second = divmod(int(self.started[i]), 60)
                draw.text((left + 960, cy), f"{minute}:{second:02d}", font=font("regular", 26),
                          fill=DIM, anchor="rm")
            y += 66
        # час і смуга
        minutes, seconds = divmod(int(elapsed), 60)
        draw.text((left, 670), f"{minutes:02d}:{seconds:02d}", font=font("bold", 92), fill=TEXT)
        draw.text((left + 290, 712), "хв від «Зупинити»", font=font("regular", 28), fill=DIM)
        bar_w = 960
        draw.rounded_rectangle((left, 810, left + bar_w, 822), radius=6, fill=(30, 40, 64))
        draw.rounded_rectangle((left, 810, left + max(12, bar_w * k), 822), radius=6, fill=(*ACCENT, 255))
        speed = self.total / (self.duration * 0.9)
        draw.text((left, 846), f"прискорено приблизно в {speed:.0f} разів · справжня збірка "
                               f"{self.total / 60:.0f} хв", font=font("regular", 24), fill=DIM)
        layer = caption_layer(self.chapter, "Поки збирається, звіт уже доступний: аналітика є одразу, 3D додається сам")
        frame.paste(layer, (0, BAND_TOP), layer)
        return frame


class Screen(Clip):
    """Відрізок запису екрана (Xbox Game Bar, OBS): кадри декодує ffmpeg послідовно, підписи - у секундах
    від початку файлу. crop - (x, y, w, h) у пікселях запису, щоб лишити саму вкладку."""

    def __init__(self, path: str, start: float, end: float, chapter: str, captions: list, crop=None,
                 fade_in=0.3, fade_out=0.3):
        self.path, self.start, self.end, self.crop = path, start, end, crop
        self.duration = end - start
        self.chapter = chapter
        self.captions = sorted(captions)
        self.fade_in, self.fade_out = fade_in, fade_out
        self.process, self.index, self.current = None, -1, None

    def _open(self):
        filters = []
        if self.crop:
            x, y, w, h = self.crop
            filters.append(f"crop={w}:{h}:{x}:{y}")
        filters += [f"fps={FPS}", f"scale={PW}:{PH}:force_original_aspect_ratio=decrease:flags=lanczos",
                    f"pad={PW}:{PH}:(ow-iw)/2:(oh-ih)/2:color=0x0b0f1a"]
        self.process = subprocess.Popen(
            ["ffmpeg", "-v", "error", "-ss", f"{self.start:.3f}", "-t", f"{self.duration + 1:.3f}", "-i", self.path,
             "-vf", ",".join(filters), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)

    caption_at = Rec.caption_at

    def render(self, local: float) -> Image.Image:
        if self.process is None:
            self._open()
        wanted = int(round(local * FPS))
        while self.index < wanted:
            data = self.process.stdout.read(PW * PH * 3)
            if len(data) < PW * PH * 3:
                break
            self.current = Image.frombytes("RGB", (PW, PH), data)
            self.index += 1
        frame = BACKDROP.copy()
        if self.current is not None:
            frame.paste(self.current, (PX, PY), PAGE_MASK)
        text, alpha = self.caption_at(self.start + local)
        layer = caption_layer(self.chapter, "")
        frame.paste(layer, (0, BAND_TOP), layer)
        if text:
            words = with_alpha(caption_layer(self.chapter, text), alpha)
            frame.paste(words, (0, BAND_TOP), words)
        return frame


LOG_STAGES = [("підготовка", 0), ("відсів", 0), ("трекінг", 1), ("навчання", 2), ("метрики", 3)]


def stage_times(subject: str) -> tuple:
    """Початки етапів збірки з логу сервісу (секунди від першого етапу) і загальна тривалість до готової сцени."""
    import re
    data = Path("G:/faceinsight/data")
    lines = (data / f"avatar_{subject}.log").read_text(encoding="utf-8", errors="replace").splitlines()
    clock = lambda h, m, s: int(h) * 3600 + int(m) * 60 + int(s)  # noqa: E731
    first, started = None, {}
    for line in lines:
        match = re.match(r"== (.+?) (\d\d):(\d\d):(\d\d)\s*$", line)
        done = re.search(r"SELF_VIDEO_DONE \S+ (\d\d):(\d\d):(\d\d)", line)
        if match:
            moment = clock(*match.groups()[1:])
            first = moment if first is None else first
            for word, group in LOG_STAGES:
                if match.group(1).startswith(word):
                    started.setdefault(group, moment - first)
        elif done and first is not None:
            started.setdefault(4, clock(*done.groups()) - first)
    jobs = json.loads((data / "avatar_jobs.json").read_text(encoding="utf-8"))
    job = jobs.get(subject, {})
    total = (job.get("завершено", 0) - job.get("створено", 0)) if job.get("завершено") else max(started.values()) + 60
    return started, total


# ---------------------------------------------------------------- сценарій

def build(live: Tape, meeting: Tape | None) -> list:
    tour = meeting or live
    clips = [
        lambda: Card([(96, "bold", TEXT, "FaceInsight"),
              (38, "regular", TEXT, "аналіз відеодзвінків: емоції, погляд і мова в реальному часі"),
              (38, "regular", DIM, "після дзвінка - звіт і 3D-аватар, що показує, куди людина дивилась")],
             5.5, footer="демо на справжньому записі камери · сервіс працює локально"),
        lambda: Rec(live, live.t("call", -0.1), live.t("builds", 4.2), "1 · дзвінок", [
            (live.t("call", -0.1), "Демо-дзвінок на реальному записі камери. Праворуч - панель, яку розширення додає в Google Meet"),
            (live.t("start", -0.3), "Одна кнопка «Почати аналіз» - далі все автоматично"),
            (live.t("start", 3.4), "Для якісного 3D панель просить повільно повернути голову ліворуч і праворуч"),
            (live.t("point_emotions", -0.4), "Емоції щокадру: мімічні одиниці FACS, відкалібровані під спокійне обличчя саме цієї людини"),
            (live.t("point_gaze", -0.4), "Карта погляду: куди людина дивиться відносно власного екрана, а не камери"),
            (live.t("point_screen", -0.4), "Частка часу «в екран», поворот голови, мовлення - 4 рази на секунду, усе локально"),
            (live.t("stop", -1.2), "«Зупинити» - і сервер сам ставить у чергу 3D-аватар кожного, у кого вистачило кадрів"),
        ], hold=1.6),
        lambda: Lapse(live, 9.0, "2 · збірка 3D", subject=live.marks["builds"]["builds"][0]),
        lambda: Rec(live, live.t("ready", -0.2), live.t("open_report", 0.35), "3 · звіт", [
            (live.t("ready", -0.2), "Готово: звіт і 3D-аватар відкриваються з тієї ж панелі"),
        ], fade_out=0.15),
        lambda: Rec(tour, tour.t("top", 0.05), tour.t("download", 3.0), "3 · звіт", [
            (tour.t("top", 0.05), "Одна сторінка зустрічі: тривалість, увага на екрані за 3D, переважна емоція, скільки разів відводив погляд"),
            (tour.t("scene", 0.2), "Ліворуч - запис дзвінка, праворуч - 3D-аватар (гаусіани на FLAME), що повторює кожен рух"),
            (tour.t("front", -0.3), "Анфас: міміка, повіки й щелепа - кадр у кадр із записом"),
            (tour.t("rays_on", -0.3), "Промені з очей показують, куди людина дивилась"),
            (tour.t("side", -0.3), "Збоку видно, чи влучає погляд в екран: зелене - в екран, червоне - повз"),
            (tour.t("orbit", 0.2), "Сцену можна обійти мишею"),
            (tour.t("overview", -0.2), "Слід погляду на площині екрана за весь дзвінок"),
            (tour.t("analytics", -0.6), "Нижче - аналітика: емоції за сесію і в часі, куди дивився"),
            (tour.t("events", -0.5), "Карта погляду й події: відвертався, підняті брови, усмішка"),
            (tour.t("download", -1.6), "Увесь звіт завантажується одним HTML-файлом"),
        ], fade_in=0.15),
        lambda: Card([(96, "bold", TEXT, "FaceInsight"),
              (36, "regular", TEXT, "Chrome-розширення для Google Meet + локальний сервіс на вашій GPU"),
              (36, "regular", ACCENT, "емоції · погляд · мова · 3D-аватар · звіт однією сторінкою"),
              (30, "regular", DIM, "відео й кадри не залишають ваш комп'ютер")], 5.5),
    ]
    return clips


def main():
    global BACKDROP
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(ROOT / "faceinsight_demo.mp4"))
    parser.add_argument("--meeting", default="", help="окремий тур звітом (rec/meeting), якщо перезнімали")
    parser.add_argument("--only", type=int, default=-1, help="зібрати лише кліп із цим номером (перевірка)")
    parser.add_argument("--stills", default="", help="тека для контрольних кадрів замість відео: кожні N с")
    parser.add_argument("--every", type=float, default=2.0)
    args = parser.parse_args()
    BACKDROP = page_backdrop()
    live = Tape("live")
    meeting = Tape(args.meeting) if args.meeting else None
    factories = build(live, meeting)
    if args.only >= 0:
        factories = [factories[args.only]]
    clips = [make() for make in factories]
    total = sum(clip.duration for clip in clips)
    print(f"кліпів {len(clips)}, тривалість {total:.1f} с", flush=True)

    if args.stills:
        out = Path(args.stills)
        out.mkdir(parents=True, exist_ok=True)
        offset = 0.0
        for number, clip in enumerate(clips):
            local = 0.0
            while local < clip.duration:
                clip.render(local).save(out / f"c{number}_{offset + local:06.1f}.jpg", quality=85)
                local += args.every
            offset += clip.duration
        return

    ffmpeg = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
         "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", args.out], stdin=subprocess.PIPE)
    black = Image.new("RGB", (W, H), BG_TOP)
    written = 0
    for number, clip in enumerate(clips):
        frames = int(round(clip.duration * FPS))
        for k in range(frames):
            local = k / FPS
            image = clip.render(local)
            fade = min(1.0, (local + 1 / FPS) / clip.fade_in if clip.fade_in else 1.0,
                       (clip.duration - local) / clip.fade_out if clip.fade_out else 1.0)
            if fade < 1.0:
                image = Image.blend(black, image, max(0.0, fade))
            ffmpeg.stdin.write(image.tobytes())
            written += 1
        print(f"  кліп {number}: {frames} кадрів", flush=True)
    ffmpeg.stdin.close()
    ffmpeg.wait()
    print(f"готово: {args.out}, {written} кадрів = {written / FPS:.1f} с", flush=True)


if __name__ == "__main__":
    main()
