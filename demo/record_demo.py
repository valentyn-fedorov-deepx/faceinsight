"""Запис демо FaceInsight зі справжніх сторінок сервісу.

Chrome без вікна (new headless рендерить WebGL на тій самій GPU через ANGLE/D3D11), справжній масштаб 1.5:
сторінка 1280×720 CSS-пікселів -> кадри 1920×1080. Кадри - через CDP Page.startScreencast; рух курсора,
кліки, прокрутка й позначки для титрів - у tape.json поруч, щоб змонтувати ролик окремим кроком.

Частини:
  probe                 - 6 с сторінки дзвінка, перевірка механіки
  live                  - дзвінок -> «Почати аналіз» -> до кінця запису -> «Зупинити» -> чекаємо збірку 3D
                          (знімки кожні 15 с для прискореної вставки) -> «Відкрити звіт і 3D-аватар» -> тур звітом
  meeting --session ID  - лише тур сторінкою зустрічі (перезйомка без нової збірки)
"""
import argparse
import asyncio
import base64
import json
import time
from pathlib import Path

from playwright.async_api import async_playwright

BASE = "http://127.0.0.1:8750"
VIEW = {"width": 1280, "height": 720}   # CSS-пікселі; з масштабом 1.5 кадри виходять 1920×1080
SCALE = 1.5
ROOT = Path(__file__).resolve().parent / "rec"


class Tape:
    """Кадри й події однієї частини."""

    def __init__(self, name: str):
        self.folder = ROOT / name
        (self.folder / "frames").mkdir(parents=True, exist_ok=True)
        (self.folder / "stills").mkdir(parents=True, exist_ok=True)
        for old in list((self.folder / "frames").glob("*.jpg")) + list((self.folder / "stills").glob("*.jpg")):
            old.unlink()
        self.frames, self.events, self.stills = [], [], []
        self.cdp = None
        self.count = 0

    async def attach(self, page):
        await self.detach()
        cdp = await page.context.new_cdp_session(page)
        self.cdp = cdp

        async def ack(session_id):
            try:
                await cdp.send("Page.screencastFrameAck", {"sessionId": session_id})
            except Exception:  # noqa: BLE001 - сторінку вже закрили
                pass

        def on_frame(params):
            name = f"{self.count:06d}.jpg"
            self.count += 1
            (self.folder / "frames" / name).write_bytes(base64.b64decode(params["data"]))
            stamp = params.get("metadata", {}).get("timestamp") or time.time()
            self.frames.append((stamp, name))
            asyncio.ensure_future(ack(params["sessionId"]))

        cdp.on("Page.screencastFrame", on_frame)
        await cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 90, "maxWidth": 1920,
                                                "maxHeight": 1080, "everyNthFrame": 2})

    async def detach(self):
        if not self.cdp:
            return
        try:
            await self.cdp.send("Page.stopScreencast")
            await self.cdp.detach()
        except Exception:  # noqa: BLE001 - сторінку могли вже закрити
            pass
        self.cdp = None

    def mark(self, name: str, **extra):
        self.events.append({"t": time.time(), "type": "mark", "name": name, **extra})
        print(f"[{time.strftime('%H:%M:%S')}] {name} {extra if extra else ''}", flush=True)

    async def still(self, page, **extra):
        name = f"{len(self.stills):05d}.jpg"
        await page.screenshot(path=str(self.folder / "stills" / name), type="jpeg", quality=90)
        self.stills.append({"t": time.time(), "name": name, **extra})

    def save(self):
        (self.folder / "tape.json").write_text(json.dumps(
            {"scale": SCALE, "frames": self.frames, "events": self.events, "stills": self.stills},
            ensure_ascii=False, indent=0), encoding="utf-8")
        print(f"збережено: {len(self.frames)} кадрів, {len(self.stills)} знімків -> {self.folder}", flush=True)


class Hand:
    """Курсор: справжні події миші + журнал позицій, щоб намалювати його на кадрах."""

    def __init__(self, tape: Tape):
        self.tape, self.page = tape, None
        self.x, self.y = VIEW["width"] * 0.55, VIEW["height"] * 0.6

    def log(self, kind: str, **extra):
        self.tape.events.append({"t": time.time(), "type": kind, "x": self.x, "y": self.y, **extra})

    async def move(self, x: float, y: float, duration: float = 0.9):
        steps = max(2, int(duration * 50))
        x0, y0 = self.x, self.y
        for step in range(1, steps + 1):
            k = step / steps
            ease = k * k * (3 - 2 * k)
            self.x, self.y = x0 + (x - x0) * ease, y0 + (y - y0) * ease
            await self.page.mouse.move(self.x, self.y)
            self.log("move")
            await asyncio.sleep(duration / steps)

    async def click(self, x: float | None = None, y: float | None = None, duration: float = 0.9):
        if x is not None:
            await self.move(x, y, duration)
            await asyncio.sleep(0.25)
        self.log("click")
        await self.page.mouse.down()
        await asyncio.sleep(0.09)
        await self.page.mouse.up()
        await asyncio.sleep(0.35)  # людина не забирає руку одразу після кліку

    async def drag(self, dx: float, dy: float, duration: float = 2.4):
        await self.page.mouse.down()
        self.log("down")
        steps = max(2, int(duration * 50))
        x0, y0 = self.x, self.y
        for step in range(1, steps + 1):
            k = step / steps
            ease = k * k * (3 - 2 * k)
            self.x, self.y = x0 + dx * ease, y0 + dy * ease
            await self.page.mouse.move(self.x, self.y)
            self.log("move", held=True)
            await asyncio.sleep(duration / steps)
        await self.page.mouse.up()
        self.log("up")


PANEL_BOX = """(selector) => {
  const host = document.querySelector('#faceinsight-panel-host');
  const element = host && host.shadowRoot.querySelector(selector);
  if (!element || element.hidden) return null;
  const r = element.getBoundingClientRect();
  return { x: r.x + r.width / 2, y: r.y + r.height / 2, left: r.x, top: r.y, w: r.width, h: r.height };
}"""

# плавна прокрутка сторінки за заданий час (вбудована smooth занадто різка для відео)
SCROLL = """([target, ms]) => new Promise((resolve) => {
  const limit = document.documentElement.scrollHeight - innerHeight;
  const start = window.scrollY, delta = Math.max(0, Math.min(limit, target)) - start, began = performance.now();
  const step = (now) => {
    const k = Math.min(1, (now - began) / ms), ease = k < .5 ? 2 * k * k : 1 - Math.pow(-2 * k + 2, 2) / 2;
    window.scrollTo(0, start + delta * ease);
    if (k < 1) requestAnimationFrame(step); else resolve(window.scrollY);
  };
  requestAnimationFrame(step);
})"""


# Рамка елемента в координатах вікна - самі, через getBoundingClientRect: bounding_box() Playwright для
# елементів в iframe при --force-device-scale-factor зсуває точку на ~25×13 px, і клік іде повз кнопку.
ELEMENT_BOX = """([frameSelector, selector]) => {
  let left = 0, top = 0, doc = document;
  if (frameSelector) {
    const holder = document.querySelector(frameSelector);
    const f = holder.getBoundingClientRect(), s = getComputedStyle(holder);
    left = f.left + parseFloat(s.borderLeftWidth); top = f.top + parseFloat(s.borderTopWidth);
    doc = holder.contentDocument;
  }
  const element = doc.querySelector(selector);
  if (!element) return null;
  const r = element.getBoundingClientRect();
  return { x: left + r.x + r.width / 2, y: top + r.y + r.height / 2, left: left + r.x, top: top + r.y,
           width: r.width, height: r.height };
}"""


async def element_box(page, selector: str, frame_selector: str | None = None):
    """Центр і рамка елемента в координатах вікна (і всередині iframe теж)."""
    return await page.evaluate(ELEMENT_BOX, [frame_selector, selector])


async def scroll_to(page, tape: Tape, selector: str | None, offset: float = 70, ms: int = 1400,
                    y: float | None = None):
    if y is None:
        y = await page.evaluate("([s, o]) => { const e = document.querySelector(s); "
                                "return e ? e.getBoundingClientRect().top + window.scrollY - o : 0; }", [selector, offset])
    tape.events.append({"t": time.time(), "type": "scroll", "to": y, "ms": ms})
    return await page.evaluate(SCROLL, [y, ms])


async def wait_viewer(page, frame_selector: str | None, timeout: float = 90):
    """Сцена завантажена й відео грає."""
    if frame_selector:
        handle = await page.wait_for_selector(frame_selector, timeout=timeout * 1000)
        frame = await handle.content_frame()
    else:
        frame = page.main_frame
    began = time.time()
    while time.time() - began < timeout:
        try:
            ready = await frame.evaluate("() => typeof scene !== 'undefined' && scene !== null"
                                         " && (!scene['відео'] || (useVideo && video.readyState >= 2))")
        except Exception:  # noqa: BLE001 - фрейм ще вантажиться
            ready = False
        if ready:
            return frame
        await asyncio.sleep(0.25)
    raise TimeoutError("3D-сцена не завантажилась")


async def launch(playwright):
    browser = await playwright.chromium.launch(
        channel="chrome", headless=True,
        args=["--autoplay-policy=no-user-gesture-required", "--hide-scrollbars",
              "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
              "--window-size=1280,800", f"--force-device-scale-factor={SCALE}"])
    context = await browser.new_context(no_viewport=True, locale="uk-UA")
    return browser, context


async def fit_window(page):
    """Підганяємо вікно так, щоб сторінка мала рівно VIEW CSS-пікселів (= 1920×1080 фізичних)."""
    cdp = await page.context.new_cdp_session(page)
    window = (await cdp.send("Browser.getWindowForTarget"))["windowId"]
    for _ in range(6):
        inner = await page.evaluate("() => [innerWidth, innerHeight]")
        dw, dh = VIEW["width"] - inner[0], VIEW["height"] - inner[1]
        if not dw and not dh:
            break
        bounds = (await cdp.send("Browser.getWindowBounds", {"windowId": window}))["bounds"]
        await cdp.send("Browser.setWindowBounds", {"windowId": window, "bounds": {
            "width": bounds["width"] + dw, "height": bounds["height"] + dh}})
        await asyncio.sleep(0.4)
    await cdp.detach()
    return await page.evaluate("() => [innerWidth, innerHeight, devicePixelRatio]")


# ---------------------------------------------------------------- частини

async def part_probe(context):
    tape = Tape("probe")
    page = await context.new_page()
    await page.goto(BASE + "/demo")
    print("вікно:", await fit_window(page), flush=True)
    await tape.attach(page)
    tape.mark("open")
    await asyncio.sleep(6)
    await tape.detach()
    tape.save()


async def point_at(page, hand, selector: str, share: float, name: str, tape: Tape):
    """Курсор показує на частину картки в панелі (без кліку) - щоб глядач знав, куди дивитись."""
    box = await page.evaluate(PANEL_BOX, selector)
    if not box:
        return
    tape.mark(name, box=box)
    await hand.move(box["left"] + box["w"] * 0.62, box["top"] + box["h"] * share, duration=1.1)


async def part_live(context, video: str, max_wait_min: float):
    tape = Tape("live")
    hand = Hand(tape)
    page = await context.new_page()
    hand.page = page
    await page.goto(f"{BASE}/demo?video={video}")
    print("вікно:", await fit_window(page), flush=True)
    await page.wait_for_function("() => { const v = document.getElementById('tile'); return v && v.currentTime > 0.05; }")
    await tape.attach(page)
    await page.mouse.move(hand.x, hand.y)
    tape.mark("call")
    await asyncio.sleep(1.2)

    button = await page.evaluate(PANEL_BOX, '[data-act="toggle"]')
    await hand.click(button["x"], button["y"], duration=1.1)
    tape.mark("start")
    started = time.time()
    await hand.move(VIEW["width"] * 0.47, VIEW["height"] * 0.58, duration=1.1)
    await asyncio.sleep(1.0)
    tape.mark("calibration_box", box=await page.evaluate(PANEL_BOX, '[data-el="turn"]'))

    # куди показує курсор під час живого аналізу: емоції -> карта погляду -> «в екран»
    plan = [(13, '[data-el="people"]', 0.26, "point_emotions"),
            (27, '[data-el="people"]', 0.66, "point_gaze"),
            (41, '[data-el="people"]', 0.93, "point_screen")]
    while time.time() - started < 120:
        if await page.evaluate("() => !!window.demoEnded"):
            break
        elapsed = time.time() - started
        if plan and elapsed >= plan[0][0]:
            _, selector, share, name = plan.pop(0)
            await point_at(page, hand, selector, share, name, tape)
        await asyncio.sleep(0.3)
    tape.mark("video_end", seconds=round(time.time() - started, 1))

    button = await page.evaluate(PANEL_BOX, '[data-act="toggle"]')
    await hand.click(button["x"], button["y"], duration=1.0)
    tape.mark("stop")
    await page.wait_for_function("() => Array.isArray(window.demoBuilds)", timeout=60000)
    builds = await page.evaluate("() => window.demoBuilds")
    session = await page.evaluate("() => window.demoSession")
    tape.mark("builds", builds=builds, session=session)
    await asyncio.sleep(0.8)
    row = await page.evaluate(PANEL_BOX, ".fi-result-row")
    if row:
        await hand.move(row["x"] - row["w"] * 0.1, row["y"] + 40, duration=1.0)
    await asyncio.sleep(4)
    await tape.detach()
    tape.save()

    # збірка 3D: знімок кожні 15 с - на монтажі це прискорена вставка
    stopped = time.time()
    while builds and time.time() - stopped < max_wait_min * 60:
        stage = await page.evaluate("() => window.demoStage || ''")
        await tape.still(page, stage=stage, elapsed=round(time.time() - stopped, 1))
        if stage and all(part in ("готово", "помилка") for part in stage.split(",")):
            break
        await asyncio.sleep(15)
    tape.mark("built", stage=await page.evaluate("() => window.demoStage || ''"),
              minutes=round((time.time() - stopped) / 60, 1))
    tape.save()

    await asyncio.sleep(1.0)
    await tape.attach(page)
    await asyncio.sleep(1.5)
    tape.mark("ready")
    await asyncio.sleep(1.5)
    row = await page.evaluate(PANEL_BOX, ".fi-result-row")
    async with context.expect_page() as popup:
        await hand.click(row["x"], row["y"], duration=1.2)
    report = await popup.value
    tape.mark("open_report", url=report.url)
    await tape.detach()
    await report.wait_for_load_state()
    print("вікно звіту:", await fit_window(report), flush=True)
    hand.page = report
    await tour_meeting(report, hand, tape)
    tape.save()
    return session


async def tour_meeting(page, hand: Hand, tape: Tape):
    """Сторінка зустрічі: зведення -> 3D (анфас, збоку, обхід, загальний план) -> аналітика -> завантаження."""
    await wait_viewer(page, "#scene-frame")
    await tape.attach(page)
    await page.mouse.move(hand.x, hand.y)
    tape.mark("top")
    await asyncio.sleep(4.5)

    await scroll_to(page, tape, ".fi-scene", offset=14, ms=1600)
    tape.mark("scene")
    canvas = await element_box(page, "#gl", "#scene-frame")
    await hand.move(canvas["left"] + canvas["width"] * 0.3, canvas["top"] + canvas["height"] * 0.3, duration=1.0)
    await asyncio.sleep(4.5)

    front = await element_box(page, "#front", "#scene-frame")
    await hand.click(front["x"], front["y"])
    tape.mark("front")
    await asyncio.sleep(2.5)
    # анфас без променів - щоб роздивитись міміку; потім промені назад
    rays = await element_box(page, '[data-toggle="rays"]', "#scene-frame")
    await hand.click(rays["x"], rays["y"], duration=0.8)
    tape.mark("rays_off")
    await hand.move(canvas["left"] + canvas["width"] * 0.92, canvas["top"] + canvas["height"] * 0.85, duration=1.0)
    await asyncio.sleep(6.0)
    await hand.click(rays["x"], rays["y"], duration=1.0)
    tape.mark("rays_on")
    await asyncio.sleep(1.5)

    side = await element_box(page, "#side", "#scene-frame")
    await hand.click(side["x"], side["y"])
    tape.mark("side")
    await asyncio.sleep(6.0)

    await hand.move(canvas["left"] + canvas["width"] * 0.66, canvas["top"] + canvas["height"] * 0.55, duration=0.9)
    tape.mark("orbit")
    await hand.drag(-canvas["width"] * 0.42, -canvas["height"] * 0.07, duration=3.4)
    await asyncio.sleep(3.0)

    reset = await element_box(page, "#reset", "#scene-frame")
    await hand.click(reset["x"], reset["y"])
    tape.mark("overview")
    await asyncio.sleep(5.0)

    await scroll_to(page, tape, "section.fi-card:nth-of-type(2) h2", offset=16, ms=1700)
    tape.mark("analytics")
    await hand.move(VIEW["width"] * 0.82, VIEW["height"] * 0.4, duration=1.0)
    await asyncio.sleep(5.5)
    await scroll_to(page, tape, ".split", offset=170, ms=1500)
    tape.mark("events")
    await asyncio.sleep(5.5)
    await scroll_to(page, tape, None, y=0, ms=1700)
    download = await element_box(page, "a[download]")
    await hand.move(download["x"], download["y"], duration=1.0)
    tape.mark("download")
    await asyncio.sleep(3.0)
    await tape.detach()


async def part_meeting(context, session: str):
    tape = Tape("meeting")
    hand = Hand(tape)
    page = await context.new_page()
    hand.page = page
    await page.goto(f"{BASE}/meeting/{session}")
    print("вікно:", await fit_window(page), flush=True)
    await tour_meeting(page, hand, tape)
    tape.save()


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("part", choices=["probe", "live", "meeting"])
    parser.add_argument("--session", default="")
    parser.add_argument("--video", default="captures/9dcfc8f92118.mp4")
    parser.add_argument("--wait", type=float, default=60, help="скільки хвилин чекати збірку")
    args = parser.parse_args()
    async with async_playwright() as playwright:
        browser, context = await launch(playwright)
        try:
            if args.part == "probe":
                await part_probe(context)
            elif args.part == "live":
                session = await part_live(context, args.video, args.wait)
                print("SESSION", session, flush=True)
            elif args.part == "meeting":
                await part_meeting(context, args.session)
        finally:
            await browser.close()


if __name__ == "__main__":
    asyncio.run(main())
