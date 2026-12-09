"""Агрегати для живої панелі й HTML-звіт зустрічі (СФ-5): емоції в часі, увага, хто скільки говорив, теми.

Звіт самодостатній: один HTML-файл з вбудованими стилями й SVG, нічого не тягне з мережі.
"""
from __future__ import annotations

import html
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

EMOTION_COLORS = {
    "радість": "#4ade80", "сум": "#60a5fa", "здивування": "#fbbf24", "страх": "#c084fc",
    "гнів": "#f87171", "огида": "#a3e635", "презирство": "#fb923c", "нейтральність": "#64748b",
    "немає обличчя": "#1f2937", "профіль": "#334155",
}
ZONE_COLORS = {"екран": "#34d399", "ліворуч": "#f59e0b", "праворуч": "#f59e0b", "вгору": "#818cf8",
               "вниз": "#fb7185", None: "#1f2937"}
STOPWORDS = set("""і й та але або що як це цей ця ці там тут так ні не на в у з із до по за від про для щоб бо
якщо коли де хто кого ким чий весь вся все всі ми ви вони він вона воно я ти мене тебе його її їх ну от ось
же б бы вже ще тільки дуже можна треба буде було бути є the and for that with this you are was not have has
had can will would there their they them from your our its about into over just like okay yeah""".split())
WORD = re.compile(r"[A-Za-zА-Яа-яЇїІіЄєҐґ']{3,}")


def _bucket(values: list, bins: int) -> list:
    """Розкладає послідовність по бінах і повертає найчастіше значення в кожному."""
    if not values:
        return []
    size = max(1, len(values) / bins)
    buckets = []
    for index in range(min(bins, len(values))):
        chunk = values[int(index * size):max(int((index + 1) * size), int(index * size) + 1)]
        buckets.append(Counter(chunk).most_common(1)[0][0] if chunk else None)
    return buckets


def live_summary(storage, session_id: str) -> dict:
    if not session_id or not storage.session(session_id):
        return {"error": "сесію не знайдено"}
    frames = storage.frames(session_id)
    captions = storage.captions(session_id)
    people = defaultdict(lambda: {"кадрів": 0, "емоції": Counter(), "зони": Counter(), "мовлення": 0})
    for row in frames:
        person = people[row["participant_id"]]
        person["кадрів"] += 1
        person["емоції"][row["emotion"]] += 1
        person["зони"][row["zone"]] += 1
        person["мовлення"] += int(row["speaking"] or 0)

    summary = {"session_id": session_id, "кадрів": len(frames), "реплік": len(captions), "учасники": {}}
    for name, person in people.items():
        total = max(person["кадрів"], 1)
        summary["учасники"][name] = {
            "кадрів": person["кадрів"],
            "емоція зараз": frames[-1]["emotion"] if frames else None,
            "емоції, %": {emotion: round(100 * count / total, 1)
                          for emotion, count in person["емоції"].most_common(4)},
            "увага (дивиться в екран), %": round(100 * person["зони"].get("екран", 0) / total, 1),
            "говорив, % кадрів": round(100 * person["мовлення"] / total, 1),
        }
    talk = Counter(row["speaker"] for row in captions if row["speaker"])
    summary["говорили, реплік"] = dict(talk.most_common(6))
    summary["останні репліки"] = [{"speaker": row["speaker"], "text": row["text"]} for row in captions[-5:]]
    summary["теми"] = keywords(captions)
    return summary


def keywords(captions: list, top: int = 12) -> list:
    counter = Counter()
    for row in captions:
        for word in WORD.findall((row["text"] or "").lower()):
            if word not in STOPWORDS:
                counter[word] += 1
    return [{"слово": word, "разів": count} for word, count in counter.most_common(top)]


EVENT_RULES = (
    # (назва, як перевірити кадр, мінімальна тривалість у секундах)
    ("усмішка", lambda aus, row: aus.get("AU12", 0) > 0.25, 0.8),
    ("підняті брови", lambda aus, row: max(aus.get("AU1", 0), aus.get("AU2", 0)) > 0.25, 0.6),
    ("нахмурився", lambda aus, row: aus.get("AU4", 0) > 0.25, 0.8),
    ("здивування", lambda aus, row: aus.get("AU5", 0) > 0.25 and aus.get("AU2", 0) > 0.2, 0.5),
    ("відвернувся", lambda aus, row: row["zone"] not in (None, "екран"), 2.5),
    ("говорив", lambda aus, row: bool(row["speaking"]), 1.0),
    ("зник з кадру", lambda aus, row: row["emotion"] == "немає обличчя", 2.0),
)


def detect_events(frames: list) -> list:
    """Перетворює потік кадрів на події «що саме сталося» - це те, що читають у звіті, а не окремі кадри.

    Подія = умова виконується підряд довше за поріг; короткі спрацювання (один кадр) відкидаються як шум."""
    events = []
    for name, predicate, min_seconds in EVENT_RULES:
        start = None
        previous = None
        for row in frames:
            aus = json.loads(row["aus"] or "{}")
            active = predicate(aus, row)
            if active and start is None:
                start = row["ts"]
            if not active and start is not None:
                if previous - start >= min_seconds:
                    events.append({"подія": name, "від": start, "до": previous, "секунд": round(previous - start, 1)})
                start = None
            previous = row["ts"]
        if start is not None and previous and previous - start >= min_seconds:
            events.append({"подія": name, "від": start, "до": previous, "секунд": round(previous - start, 1)})
    return sorted(events, key=lambda event: event["від"])


def gaze_map_svg(frames: list, size: int = 220) -> str:
    """Теплова карта напрямку погляду: куди людина дивилась за сесію (кути повороту й нахилу).

    Центр - прямо в екран; сітка 12x12 по діапазону +-60 градусів, яскравість = скільки кадрів там було."""
    grid = defaultdict(int)
    limit, cells = 60.0, 12
    for row in frames:
        gaze = json.loads(row["gaze"] or "{}")
        if "yaw" not in gaze:
            continue
        # відносно власного екрана людини (центр рахує аналіз), як і зона «в екран»
        centre = gaze.get("центр") or [0.0, 0.0]
        yaw, pitch = gaze["yaw"] - centre[0], gaze["pitch"] - centre[1]
        x = min(cells - 1, max(0, int((yaw + limit) / (2 * limit) * cells)))
        y = min(cells - 1, max(0, int((limit - pitch) / (2 * limit) * cells)))
        grid[(x, y)] += 1
    if not grid:
        return '<div class="fi-empty">немає даних про погляд</div>'
    peak = max(grid.values())
    step = size / cells
    rects = "".join(
        f'<rect x="{x * step:.1f}" y="{y * step:.1f}" width="{step:.1f}" height="{step:.1f}" '
        f'fill="rgba(56,189,248,{0.08 + 0.92 * count / peak:.2f})"><title>{count} кадрів</title></rect>'
        for (x, y), count in grid.items())
    middle = size / 2
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 {size} {size}" style="background:#0f172a;border-radius:10px">'
            f'{rects}<line x1="{middle}" y1="0" x2="{middle}" y2="{size}" stroke="#334155" stroke-dasharray="3 3"/>'
            f'<line x1="0" y1="{middle}" x2="{size}" y2="{middle}" stroke="#334155" stroke-dasharray="3 3"/>'
            f'<circle cx="{middle}" cy="{middle}" r="4" fill="none" stroke="#34d399" stroke-width="2"/></svg>')


def _timeline_svg(buckets: list, colors: dict, height: int = 34) -> str:
    if not buckets:
        return '<div class="fi-empty">немає даних</div>'
    width = max(len(buckets), 1)
    bars = "".join(
        f'<rect x="{i}" y="0" width="1" height="{height}" fill="{colors.get(value, "#1f2937")}"><title>{html.escape(str(value))}</title></rect>'
        for i, value in enumerate(buckets))
    return f'<svg class="timeline" viewBox="0 0 {width} {height}" preserveAspectRatio="none">{bars}</svg>'


def _legend(colors: dict) -> str:
    items = "".join(f'<span class="chip"><i style="background:{color}"></i>{html.escape(str(name))}</span>'
                    for name, color in colors.items() if name)
    return f'<div class="legend">{items}</div>'


EVENT_COLORS = {"усмішка": "#4ade80", "підняті брови": "#fbbf24", "нахмурився": "#f87171",
                "здивування": "#c084fc", "відвернувся": "#fb923c", "говорив": "#38bdf8",
                "зник з кадру": "#64748b"}


def _events_table(events: list, started_at: float, limit: int = 40) -> str:
    if not events:
        return '<div class="fi-empty">подій не зафіксовано</div>'
    rows = "".join(
        f'<tr><td class="t">{int((event["від"] - started_at) // 60):02d}:{int((event["від"] - started_at) % 60):02d}</td>'
        f'<td><span class="dot" style="background:{EVENT_COLORS.get(event["подія"], "#64748b")}"></span>'
        f'{html.escape(event["подія"])}</td><td class="t">{event["секунд"]:.1f} с</td></tr>'
        for event in events[:limit])
    more = f'<div class="hint">показано {min(len(events), limit)} із {len(events)}</div>' if len(events) > limit else ""
    return f"<table class='events-table'>{rows}</table>{more}"


TOPBAR = """<div class="fi-topbar"><span class="fi-logo"></span><span class="fi-brand">FaceInsight</span>
<nav><a class="fi-link" href="/">сесії</a><a class="fi-link" href="/live">живий аналіз</a>
<a class="fi-link" href="/mock">демо</a></nav></div>"""

STYLE_TAG = ""  # заповнюється при старті сервісу: вбудовані стилі для завантаженого звіту


STATE_TAG = {"готово": "ok", "помилка": "danger", "немає завдання": ""}


def avatar_page(subject: str) -> str:
    """Сторінка 3D-аватара (СФ-3): стан збірки, відтворення розмови з поглядом і решта матеріалів."""
    import avatar_jobs

    job = avatar_jobs.jobs().get(subject, {})
    artifacts = avatar_jobs.artifacts(subject)
    state = str(job.get("стан", "немає завдання"))
    done = state in ("готово", "помилка", "немає завдання")
    replay_job = avatar_jobs.jobs().get(f"replay_{subject}", {})
    rendering = replay_job.get("стан") == "відтворення"

    # 1. Показники: якість аватара + увага з відтворення
    metrics = artifacts.get("метрики")
    # Сцена рахує промінь із реальних позицій очей, а відео-відтворення - з центру голови.
    # Два різні відсотки на одній сторінці виглядали б як помилка, тому показуємо точніший.
    attention = artifacts.get("увага") or {}
    if artifacts.get("сцена"):
        attention = json.loads(Path(artifacts["сцена"]).read_text(encoding="utf-8"))
    stats = []
    if metrics:
        row = next(iter(metrics.values()))
        stats += [(f'{row.get("PSNR", 0):.2f}', "PSNR, дБ", "ok" if row.get("PSNR", 0) >= 29 else "warn"),
                  (f'{row.get("LPIPS", 0):.3f}', "LPIPS, менше краще", ""),
                  (f'{row.get("SSIM", 0):.3f}', "SSIM", "")]
    if attention:
        stats.append((f'{attention.get("дивився в екран, %", 0):.0f}%', "часу дивився в екран", "ok"))
        if attention.get("відводив погляд, разів") is not None:
            stats.append((str(attention["відводив погляд, разів"]), "разів відводив погляд", ""))
    stats_html = ('<div class="fi-stats">' + "".join(
        f'<div class="fi-stat {kind}"><div class="fi-stat-value">{value}</div>'
        f'<div class="fi-stat-label">{label}</div></div>' for value, label, kind in stats)
        + "</div>") if stats else ""

    # 2. Жива 3D-сцена - головне: її можна покрутити й побачити промені погляду
    if artifacts.get("сцена"):
        scene_block = (f'<section class="fi-card"><h3>Розмова у 3D</h3>'
                       f'<iframe class="fi-scene" src="/viewer?subject={html.escape(subject)}"'
                       f' title="3D-сцена погляду"></iframe>'
                       f'<div class="fi-note" style="margin-top:9px">Голова рухається точно так, як у розмові,'
                       f' а промені з очей показують, куди людина дивилась у цей момент. Тягніть мишею, щоб'
                       f' обійти сцену, колесом - наблизитись.</div></section>')
    elif state == "готово":
        scene_block = (f'<section class="fi-card"><h3>Розмова у 3D</h3>'
                       f'<div class="fi-note" style="margin-bottom:10px">Цей аватар навчений до появи'
                       f' переглядача - сцену треба вивантажити окремо, це близько хвилини.</div>'
                       f'<button class="fi-btn primary" onclick="buildScene(this)">Побудувати 3D-сцену</button>'
                       f'<span class="fi-note" id="scene-state"></span></section>')
    else:
        scene_block = ""

    # 3. Відтворення розмови відео - для перегляду без обертання
    replay_path = artifacts.get("відтворення розмови з поглядом")
    if replay_path:
        replay_block = (f'<section class="fi-card"><h3>Відтворення розмови аватаром</h3>'
                        f'<video class="fi-video" src="/artifact?path={html.escape(str(replay_path))}"'
                        f' controls loop></video>'
                        f'<div class="fi-note" style="margin-top:9px">Ліворуч - кадр розмови, посередині - той самий'
                        f' рух на 3D-моделі, праворуч - куди людина дивилась у цей момент. Смуга внизу показує'
                        f' увагу за всю розмову.</div></section>')
    elif state != "готово":
        replay_block = ('<section class="fi-card"><h3>Відтворення розмови</h3><div class="fi-note">'
                        'Буде доступне, щойно завершиться навчання аватара.</div></section>')
    else:
        replay_block = (f'<section class="fi-card"><h3>Відтворення розмови</h3>'
                        f'<div class="fi-note" style="margin-bottom:10px">Модель програє ті самі рухи, що були в'
                        f' розмові, і покаже траєкторію погляду у 3D. Рендер триває кілька хвилин.</div>'
                        f'<button class="fi-btn primary" onclick="replay(this)"'
                        f'{" disabled" if rendering else ""}>'
                        f'{"рендерю…" if rendering else "Відтворити розмову з траєкторією погляду"}</button>'
                        f'<span class="fi-note" id="replay-state"></span></section>')

    # 3. Решта матеріалів
    skip = {"метрики", "увага", "сцена", "відтворення розмови з поглядом"}
    blocks = []
    for name, path in artifacts.items():
        if name in skip:
            continue
        source = f"/artifact?path={html.escape(str(path))}"
        media = (f'<video class="fi-video" src="{source}" controls loop muted></video>'
                 if str(path).endswith(".mp4") else f'<img class="fi-shot" src="{source}">')
        blocks.append(f'<section class="fi-card"><h3>{html.escape(name)}</h3>{media}</section>')
    gallery = ('<div class="fi-gallery">' + "".join(blocks) + "</div>") if blocks else (
        '<div class="fi-card fi-note">Поки немає готових матеріалів. Коли навчання завершиться, тут зʼявляться'
        ' обліт камерою, повороти голови й сітка ручного керування виразом.</div>')

    hint = job.get("очікувано")
    return f"""<!doctype html><html lang="uk"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>3D-аватар · {html.escape(subject)}</title>
<link rel="stylesheet" href="/static/theme.css">
<style>
  h3 {{ font-size: 10.5px; text-transform: uppercase; letter-spacing: .07em; color: var(--text-faint);
        margin: 0 0 10px; font-weight: 600; }}
  section.fi-card {{ margin-bottom: 14px; }}
  .fi-gallery {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(330px, 1fr)); gap: 14px; }}
  .fi-scene {{ width: 100%; height: 620px; border: 1px solid var(--line); border-radius: var(--radius-sm);
    background: var(--bg-sunken); display: block; }}
  .fi-gallery section.fi-card {{ margin: 0; }}
  .fi-name-row {{ display: flex; align-items: center; gap: 10px; flex-wrap: wrap; margin-bottom: 18px; }}
</style>
</head><body class="fi-page"><div class="fi-wrap">
{TOPBAR}
<div class="fi-name-row">
  <h1 class="fi-h1" style="margin:0">{html.escape(subject)}</h1>
  <span class="fi-tag {STATE_TAG.get(state, 'warn')}">{html.escape(state)}</span>
  {f'<span class="fi-note">{html.escape(str(hint))}</span>' if hint and state == "навчання" else ""}
</div>
{stats_html}
{scene_block}
{replay_block}
{gallery}
<script>
  async function replay(button) {{
    button.disabled = true;
    document.getElementById('replay-state').textContent = ' рендерю… сторінка оновиться сама';
    const response = await fetch('/api/replay', {{ method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ subject: {subject!r} }}) }});
    const data = await response.json();
    if (data.error) document.getElementById('replay-state').textContent = ' помилка: ' + data.error;
    else setTimeout(() => location.reload(), 20000);
  }}
  async function buildScene(button) {{
    button.disabled = true;
    document.getElementById('scene-state').textContent = ' будую… сторінка оновиться сама';
    const response = await fetch('/api/scene', {{ method: 'POST',
      headers: {{ 'Content-Type': 'application/json' }},
      body: JSON.stringify({{ subject: {subject!r} }}) }});
    const data = await response.json();
    if (data.error) document.getElementById('scene-state').textContent = ' помилка: ' + data.error;
    else setTimeout(() => location.reload(), 15000);
  }}
  // поки щось рахується - сторінка оновлюється сама, щоб не тиснути F5
  if ({str(not done or rendering).lower()}) setTimeout(() => location.reload(), 20000);
</script>
</div></body></html>"""


def meeting_page(storage, session_id: str, embed_css: bool = False) -> str | None:
    """Єдина сторінка зустрічі (СФ-5 + СФ-3): зведення, 3D-сцена, аналітика, розмова."""
    import avatar_jobs

    session = storage.session(session_id)
    if not session:
        return None
    frames = storage.frames(session_id)
    captions = storage.captions(session_id)
    participants = {row["participant_id"]: row for row in storage.participants(session_id)}
    duration = (session["ended_at"] or (frames[-1]["ts"] if frames else session["started_at"])) - session["started_at"]

    by_person = defaultdict(list)
    for row in frames:
        by_person[row["participant_id"]].append(row)

    # --- аватари цієї зустрічі: по одному на учасника, у кого були кадри ---
    jobs = avatar_jobs.jobs()
    prefix = f"meet_{session_id}"
    safe_names = {avatar_jobs.safe_name(raw): row.get("display_name") or raw for raw, row in participants.items()}
    avatars = []
    for name in sorted(jobs):
        if not (name == prefix or name.startswith(prefix + "_")) or name.startswith(("replay_", "scene_")):
            continue
        job = jobs[name]
        found = avatar_jobs.artifacts(name)
        scene_data = (json.loads(Path(found["сцена"]).read_text(encoding="utf-8"))
                      if found.get("сцена") else {})
        avatars.append({"субʼєкт": name, "стан": str(job.get("стан", "")), "завдання": job,
                        "імʼя": safe_names.get(name[len(prefix) + 1:], "учасник"),
                        "сцена": scene_data, "артефакти": found})
    # спершу ті, у кого вже є сцена, далі - за кількістю відтворених кадрів
    avatars.sort(key=lambda item: (not item["сцена"], -item["сцена"].get("кадрів", 0)))
    ready = [item for item in avatars if item["сцена"]]
    building = any(item["стан"] not in ("готово", "помилка", "") for item in avatars)
    scene = ready[0]["сцена"] if len(avatars) == 1 and ready else {}

    # --- зведення згори ---
    all_zones = Counter(row["zone"] for row in frames)
    attention = 100 * all_zones.get("екран", 0) / max(len(frames), 1)
    if scene:
        attention = scene["дивився в екран, %"]
    states = {"немає обличчя", "профіль"}
    top = Counter(row["emotion"] for row in frames if row["emotion"] not in states).most_common(1)
    overview = [(f"{duration / 60:.0f} хв", "тривалість", ""),
                (str(len(by_person)), "учасників", ""),
                (f"{attention:.0f}%", "увага на екрані · 3D" if scene else "увага на екрані",
                 "ok" if attention >= 60 else "warn"),
                (top[0][0] if top else "—", "переважна емоція", ""),
                (str(len(captions)), "реплік розпізнано", "")]
    if scene:
        overview.append((str(scene.get("відводив погляд, разів", 0)), "разів відводив погляд", ""))
    overview_html = '<div class="fi-stats">' + "".join(
        f'<div class="fi-stat {kind}"><div class="fi-stat-value">{html.escape(str(value))}</div>'
        f'<div class="fi-stat-label">{label}</div></div>' for value, label, kind in overview) + "</div>"

    # --- 3D ---
    stage_words = {"у черзі": "у черзі", "конвертація": "готую відео", "збірка": "готую кадри",
                   "підготовка": "готую кадри", "відсів": "відсіваю кадри без обличчя",
                   "трекінг": "шукаю рухи голови", "навчання": "навчаю модель", "метрики": "рахую якість",
                   "3D-сцена": "збираю 3D-сцену"}
    pending = "".join(
        f'<div class="fi-pending"><b>{html.escape(item["імʼя"])}</b>'
        f'<span class="fi-tag {"danger" if item["стан"] == "помилка" else "warn"}">'
        f'{html.escape(stage_words.get(item["стан"], item["стан"]))}</span></div>'
        for item in avatars if not item["сцена"])
    if ready and embed_css:
        # у завантаженому файлі жива сцена не відкриється (їй потрібен сервіс), тому лишаємо цифри
        rows = "".join(
            f'<div class="metrics" style="margin-bottom:10px"><div><b>{html.escape(item["імʼя"])}</b>'
            f'<span>учасник</span></div><div><b>{item["сцена"]["дивився в екран, %"]:.0f}%</b>'
            f'<span>часу дивився в екран</span></div><div><b>{item["сцена"].get("відводив погляд, разів", 0)}</b>'
            f'<span>разів відводив погляд</span></div></div>' for item in ready)
        three = (f'<section class="fi-card"><h2>Розмова у 3D</h2>{rows}'
                 f'<div class="hint">Саму сцену з променями погляду видно у застосунку: '
                 f'127.0.0.1:8750/meeting/{html.escape(session_id)}</div></section>')
    elif ready:
        first = ready[0]
        tabs = "".join(
            f'<button class="fi-btn{" primary" if index == 0 else ""}" data-scene="{html.escape(item["субʼєкт"])}">'
            f'{html.escape(item["імʼя"])} · {item["сцена"]["дивився в екран, %"]:.0f}% в екран</button>'
            for index, item in enumerate(ready)) if len(ready) > 1 else ""
        three = (f'<section class="fi-card"><div class="fi-head-row"><h2>Розмова у 3D</h2>'
                 f'<a class="fi-btn ghost" id="scene-link" href="/avatar/{html.escape(first["субʼєкт"])}">'
                 f'усі матеріали аватара</a></div>'
                 + (f'<div class="fi-tabs">{tabs}</div>' if tabs else "")
                 + f'<iframe class="fi-scene" id="scene-frame" src="/viewer?subject={html.escape(first["субʼєкт"])}"'
                 f' title="3D-сцена погляду"></iframe>'
                 f'<div class="hint">Голова рухається точно так, як у розмові, промені з очей показують,'
                 f' куди людина дивилась. Тягніть мишею, щоб обійти сцену; пробіл - пауза.</div>'
                 + (f'<div style="margin-top:12px">{pending}</div>' if pending else "")
                 + '</section>')
    elif avatars:
        three = (f'<section class="fi-card"><h2>Розмова у 3D</h2>'
                 f'<div class="fi-note">Аватари збираються по черзі - кілька хвилин на людину.'
                 f' Сторінка оновиться сама.</div><div style="margin-top:10px">{pending}</div>'
                 + ('<div class="fi-progress"><i></i></div>' if building else "") + '</section>')
    else:
        three = ('<section class="fi-card"><h2>Розмова у 3D</h2><div class="fi-note">'
                 'Аватар не збирався: ні в кого з учасників не набралось 60 кадрів з обличчям '
                 '(це близько 15 секунд у кадрі).</div></section>')

    # --- аналітика по людях ---
    blocks = []
    for person, rows in by_person.items():
        name = html.escape(participants.get(person, {}).get("display_name") or person)
        emotions = Counter(row["emotion"] for row in rows if row["emotion"] not in states)
        zones = Counter(row["zone"] for row in rows)
        total = max(len(rows), 1)
        readable = max(sum(emotions.values()), 1)
        personal = 100 * zones.get("екран", 0) / total
        speaking = 100 * sum(int(row["speaking"] or 0) for row in rows) / total
        blinks = sum(1 for row in rows if (json.loads(row["signals"] or "{}").get("моргання") or 0) > 0.5)
        bars = "".join(
            f'<div class="bar"><span>{html.escape(emotion)}</span>'
            f'<i style="width:{100 * count / readable:.1f}%;background:{EMOTION_COLORS.get(emotion, "#64748b")}"></i>'
            f'<b>{100 * count / readable:.0f}%</b></div>'
            for emotion, count in emotions.most_common(6)) or '<div class="fi-empty">обличчя не було видно</div>'
        blocks.append(f"""
        <section class="fi-card">
          <h2>{name}</h2>
          <div class="metrics">
            <div><b>{personal:.0f}%</b><span>в екран · жива оцінка</span></div>
            <div><b>{speaking:.0f}%</b><span>часу говорив</span></div>
            <div><b>{blinks}</b><span>моргань</span></div>
            <div><b>{len(rows)}</b><span>кадрів</span></div>
          </div>
          {'<div class="hint">Жива оцінка рахує кадри без обличчя й у профіль як «не в екран», а 3D-сцена - лише кадри, де голову відстежено, і перетинає промінь погляду з площиною екрана. Тому 3D-відсоток зазвичай вищий і точніший.</div>' if scene else ''}
          <h3>Емоції за сесію</h3>
          {bars}
          <div class="hint">Відсотки рахуються по {readable} кадрах, де обличчя видно анфас - це
            {100 * readable / total:.0f}% запису. Решту часу людина була у профіль або поза кадром,
            і за мімікою там судити не можна.</div>
          <h3>Емоції в часі</h3>
          {_timeline_svg(_bucket([row["emotion"] for row in rows], 300), EMOTION_COLORS)}
          {_legend(EMOTION_COLORS)}
          <h3>Куди дивився</h3>
          {_timeline_svg(_bucket([row["zone"] for row in rows], 300), ZONE_COLORS)}
          {_legend(ZONE_COLORS)}
          <div class="split">
            <div><h3>Карта погляду</h3>{gaze_map_svg(rows)}
              <div class="hint">центр - прямо в екран, крок сітки 10°</div></div>
            <div class="events"><h3>Події</h3>{_events_table(detect_events(rows), session["started_at"])}</div>
          </div>
        </section>""")

    talk = Counter(row["speaker"] for row in captions if row["speaker"])
    talk_rows = "".join(f"<tr><td>{html.escape(speaker)}</td><td>{count}</td></tr>"
                        for speaker, count in talk.most_common())
    topic_rows = "".join(f'<span class="chip">{html.escape(item["слово"])} <b>{item["разів"]}</b></span>'
                         for item in keywords(captions))
    transcript = "".join(
        f'<div class="line"><span class="who">{html.escape(row["speaker"] or "?")}</span>'
        f'<span class="what">{html.escape(row["text"] or "")}</span></div>' for row in captions[-200:])

    title = html.escape(session["title"] or "Зустріч")
    started = time.strftime("%d.%m.%Y, %H:%M", time.localtime(session["started_at"]))
    style = STYLE_TAG if embed_css else '<link rel="stylesheet" href="/static/theme.css">'
    toolbar = "" if embed_css else f"""<div class="top">
<a class="fi-btn" href="/api/export/{html.escape(session_id)}.json">експорт JSON</a>
<a class="fi-btn" href="/api/export/{html.escape(session_id)}.csv">експорт CSV</a>
<a class="fi-btn primary" href="/meeting/{html.escape(session_id)}?download=1" download>Завантажити звіт</a></div>"""
    refresh = ("<script>setTimeout(() => location.reload(), 20000);</script>"
               if building and not embed_css else "")

    return f"""<!doctype html><html lang="uk"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FaceInsight - {title}</title>
{style}
<style>
  .fi-wrap {{ max-width: 1100px; }}
  section.fi-card {{ margin-bottom: 16px; }}
  h2 {{ font-size: 17px; margin: 0 0 12px; }}
  h3 {{ font-size: 10.5px; text-transform: uppercase; letter-spacing: .07em; color: var(--text-faint);
    margin: 18px 0 8px; font-weight: 600; }}
  .fi-head-row {{ display: flex; align-items: center; justify-content: space-between; gap: 12px;
    flex-wrap: wrap; margin-bottom: 12px; }}
  .fi-head-row h2 {{ margin: 0; }}
  .fi-scene {{ width: 100%; height: 620px; border: 1px solid var(--line); border-radius: var(--radius-sm);
    background: var(--bg-sunken); display: block; }}
  .fi-tabs {{ display: flex; gap: 6px; flex-wrap: wrap; margin-bottom: 10px; }}
  .fi-pending {{ display: flex; align-items: center; gap: 10px; font-size: 13px; margin-top: 6px; }}
  .fi-progress {{ height: 4px; border-radius: 99px; background: var(--bg-sunken); overflow: hidden;
    margin-top: 12px; }}
  .fi-progress i {{ display: block; height: 100%; width: 35%; background: var(--accent);
    animation: slide 1.6s ease-in-out infinite; }}
  @keyframes slide {{ 0% {{ margin-left: -35%; }} 100% {{ margin-left: 100%; }} }}
  .metrics {{ display: flex; gap: 26px; flex-wrap: wrap; }}
  .metrics div {{ display: flex; flex-direction: column; }}
  .metrics b {{ font-size: 24px; }} .metrics span {{ color: var(--text-dim); font-size: 12px; }}
  .bar {{ display: grid; grid-template-columns: 120px 1fr 44px; align-items: center; gap: 10px; margin: 3px 0; }}
  .bar i {{ height: 9px; border-radius: 5px; display: block; }}
  .bar b {{ text-align: right; color: var(--text-dim); font-weight: 500; font-size: 12px; }}
  .bar span {{ font-size: 12px; color: var(--text-dim); }}
  .timeline {{ width: 100%; height: 34px; border-radius: 7px; display: block; }}
  .legend {{ margin-top: 7px; display: flex; flex-wrap: wrap; gap: 5px; }}
  .legend .chip {{ display: inline-flex; align-items: center; gap: 6px; background: var(--bg-sunken);
    border: 1px solid var(--line); border-radius: 99px; padding: 3px 10px; font-size: 11px; color: var(--text-dim); }}
  .legend .chip i {{ width: 9px; height: 9px; border-radius: 3px; display: block; }}
  .chip {{ display: inline-block; background: var(--bg-sunken); border: 1px solid var(--line);
    border-radius: 99px; padding: 3px 10px; margin: 3px 4px 0 0; font-size: 12px; color: var(--text-dim); }}
  .chip b {{ color: var(--text); margin-left: 4px; }}
  table {{ border-collapse: collapse; }} td {{ padding: 3px 16px 3px 0; font-size: 13px; }}
  .line {{ display: grid; grid-template-columns: 150px 1fr; gap: 10px; padding: 3px 0;
    border-bottom: 1px solid var(--line); font-size: 13px; }}
  .who {{ color: #60a5fa; }}
  .split {{ display: flex; gap: 26px; flex-wrap: wrap; align-items: flex-start; margin-top: 12px; }}
  .split > div {{ flex: 1 1 220px; }} .events {{ flex: 2 1 320px; }}
  .hint {{ color: var(--text-faint); font-size: 11px; margin-top: 5px; }}
  .events-table {{ width: 100%; }}
  .events-table td {{ padding: 3px 10px 3px 0; border-bottom: 1px solid var(--line); }}
  .events-table .t {{ color: var(--text-dim); font-variant-numeric: tabular-nums; width: 58px; }}
  .dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; margin-right: 8px; }}
  .top {{ display: flex; gap: 8px; align-items: center; margin-bottom: 18px; flex-wrap: wrap; }}
  a.fi-btn {{ text-decoration: none; display: inline-block; }}
</style></head><body class="fi-page"><div class="fi-wrap">
{"" if embed_css else TOPBAR}
<h1 class="fi-h1">{title}</h1>
<div class="fi-sub">{started} · сесія {html.escape(session_id)} ·
режим згоди: {html.escape(session["consent_mode"] or "?")}</div>
{toolbar}
{overview_html}
{three}
{"".join(blocks) or '<section class="fi-card"><div class="fi-empty">кадрів не записано</div></section>'}
<section class="fi-card">
  <h2>Про що говорили</h2>
  <h3>Ключові слова</h3><div>{topic_rows or '<span class="fi-empty">реплік не було</span>'}</div>
  <h3>Хто скільки реплік</h3><table>{talk_rows or '<tr><td class="fi-empty">порожньо</td></tr>'}</table>
  <h3>Стенограма (останні 200 реплік)</h3>{transcript or '<div class="fi-empty">порожньо</div>'}
</section>
{refresh}
<script>
  // перемикач між учасниками: та сама сторінка, інша сцена
  for (const button of document.querySelectorAll('[data-scene]')) {{
    button.onclick = () => {{
      document.getElementById('scene-frame').src = '/viewer?subject=' + encodeURIComponent(button.dataset.scene);
      document.getElementById('scene-link').href = '/avatar/' + encodeURIComponent(button.dataset.scene);
      for (const other of document.querySelectorAll('[data-scene]')) other.className = 'fi-btn';
      button.className = 'fi-btn primary';
    }};
  }}
</script>
</div></body></html>"""


def build_report(storage, session_id: str) -> str | None:
    """Стара назва: звіт і сторінка зустрічі - тепер одне й те саме."""
    return meeting_page(storage, session_id)
