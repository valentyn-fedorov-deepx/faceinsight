"""Підсумки сесії з покадрових рядків: увага, мовлення, вирази, моменти для перегляду, хронологія.

Формулювання нейтральні («дивився праворуч 6.1 с»): система показує, що видно на відео, а висновки
робить людина. Вирази обличчя - це вирази, а не почуття.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

import numpy as np

from .face import AU_NAMES, GAZE_CENTRE_PITCH, GAZE_CENTRE_YAW, screen_zone

AWAY_MIN_S = 2.0        # погляд повз екран коротше - звичайне моргання очима, не подія
LOST_MIN_S = 2.0        # обличчя немає довше - подія «немає в кадрі»
GAP_MERGE_S = 0.6       # короткі розриви всередині події не рвуть її на дві
EXPRESSION_RULES = (    # (назва, перевірка AU, мінімальна тривалість)
    ("усмішка", lambda a: a.get("AU12", 0) > 0.25, 0.8),
    ("підняті брови", lambda a: max(a.get("AU1", 0), a.get("AU2", 0)) > 0.3, 0.6),
    ("нахмурені брови", lambda a: a.get("AU4", 0) > 0.3, 0.8),
)
STOPWORDS = set("""і й та але або що як це цей ця ці там тут так ні не на в у з із до по за від про для щоб бо
якщо коли де хто кого ким чий весь вся все всі ми ви вони він вона воно я ти мене тебе його її їх ну от ось
же б бы вже ще тільки дуже можна треба буде було бути є the and for that with this you are was not have has
had can will would there their they them from your our its about into over just like okay yeah""".split())
WORD = re.compile(r"[A-Za-zА-Яа-яЇїІіЄєҐґ']{3,}")
FILLERS = ("ну", "типу", "ееее", "еее", "ммм", "значить", "коротше", "як би", "um", "uh", "like")


def _load(row: dict, key: str) -> dict:
    try:
        return json.loads(row.get(key) or "{}")
    except (TypeError, ValueError):
        return {}


def _runs(rows: list, predicate, min_seconds: float, step: float) -> list:
    """Неперервні відрізки, де умова виконується (розриви до GAP_MERGE_S зшиваються)."""
    runs, start, last = [], None, None
    for row in rows:
        if predicate(row):
            if start is None or row["ts"] - last > GAP_MERGE_S + step:
                if start is not None and last - start + step >= min_seconds:
                    runs.append((start, last + step))
                start = row["ts"]
            last = row["ts"]
    if start is not None and last - start + step >= min_seconds:
        runs.append((start, last + step))
    return runs


def recentre(rows: list) -> list:
    """Зони погляду відносно центру екрана за ВСЮ сесію людини.

    Наживо центр - медіана останніх кадрів, і перші ~7 с (поки її немає) зона рахується від камери: звідти
    хибні «дивився вгору/вниз» на старті. У звіті вже відомий увесь запис - рахуємо від загальної медіани."""
    gazes = [_load(r, "gaze") for r in rows]
    yaws = [g["yaw"] for g, r in zip(gazes, rows) if "yaw" in g and r["emotion"] != "немає обличчя"]
    if len(yaws) < 10:
        return rows
    pitches = [g["pitch"] for g, r in zip(gazes, rows) if "pitch" in g and r["emotion"] != "немає обличчя"]
    centre = (float(np.clip(np.median(yaws), -GAZE_CENTRE_YAW, GAZE_CENTRE_YAW)),
              float(np.clip(np.median(pitches), *GAZE_CENTRE_PITCH)))
    out = []
    for gaze, row in zip(gazes, rows):
        if "yaw" in gaze and row["emotion"] != "немає обличчя":
            row = dict(row, zone=screen_zone(gaze["yaw"] - centre[0], gaze["pitch"] - centre[1]))
        out.append(row)
    return out


def participant_summary(rows: list, origin: float, emotions_on: bool = True) -> dict:
    """Підсумок однієї людини. origin - час початку сесії (абсолютний), щоб моменти були від нуля."""
    rows = recentre(rows)
    total = len(rows)
    if not total:
        return {"frames": 0}
    step = float(np.median(np.diff([r["ts"] for r in rows]))) if total > 1 else 0.25
    step = min(max(step, 0.05), 1.0)
    visible = [r for r in rows if r["emotion"] != "немає обличчя" and r["zone"]]
    on_screen = sum(r["zone"] == "екран" for r in visible)
    speaking = sum(int(r["speaking"] or 0) for r in visible)
    duration = (rows[-1]["ts"] - rows[0]["ts"]) + step

    # погляд повз екран: куди саме - найчастіша зона в межах відрізка
    moments = []
    for start, end in _runs(visible, lambda r: r["zone"] != "екран", AWAY_MIN_S, step):
        zones = Counter(r["zone"] for r in visible if start <= r["ts"] < end and r["zone"] != "екран")
        where = zones.most_common(1)[0][0] if zones else "вбік"
        moments.append({"kind": "away", "label": f"дивився {where}", "zone": where,
                        "start": round(start - origin, 2), "end": round(end - origin, 2), "seconds": round(end - start, 1)})
    for start, end in _runs(rows, lambda r: r["emotion"] == "немає обличчя", LOST_MIN_S, step):
        moments.append({"kind": "lost", "label": "немає в кадрі", "start": round(start - origin, 2),
                        "end": round(end - origin, 2), "seconds": round(end - start, 1)})
    expressions = Counter()
    top_aus = {}
    if emotions_on:
        parsed = [(r, _load(r, "aus")) for r in visible]
        for name, check, minimum in EXPRESSION_RULES:
            for start, end in _runs([dict(r, _aus=a) for r, a in parsed], lambda r, c=check: c(r["_aus"]), minimum, step):
                moments.append({"kind": "expression", "label": name, "start": round(start - origin, 2),
                                "end": round(end - origin, 2), "seconds": round(end - start, 1)})
        readable = [r for r in visible if r["emotion"] not in (None, "профіль")]
        expressions = Counter(r["emotion"] for r in readable)
        if parsed:
            mean = defaultdict(float)
            for _, aus in parsed:
                for code, value in aus.items():
                    mean[code] += value / len(parsed)
            top_aus = {code: round(value, 3) for code, value in sorted(mean.items(), key=lambda kv: -kv[1])[:5]}
    blinks = 0
    previous = 0.0
    for r in visible:
        value = (_load(r, "signals").get("моргання") or 0)
        if value > 0.5 and previous <= 0.5:
            blinks += 1
        previous = value
    moments.sort(key=lambda m: m["start"])
    away = [m for m in moments if m["kind"] == "away"]
    readable_total = max(sum(expressions.values()), 1)
    return {
        "frames": total,
        "duration": round(duration, 1),
        "visible": round(100 * len(visible) / total, 1),                       # обличчя в кадрі, %
        "attention": round(100 * on_screen / max(len(visible), 1), 1),         # в екран, коли видно, %
        "speaking": round(100 * speaking / max(len(visible), 1), 1),
        "away_count": len(away),
        "away_longest": max((m["seconds"] for m in away), default=0.0),
        "blinks_per_min": round(blinks / max(duration / 60, 1e-6), 1) if duration > 20 else None,
        "expressions": {name: round(100 * count / readable_total, 1) for name, count in expressions.most_common(6)}
        if emotions_on else None,
        "top_aus": [{"code": code, "name": AU_NAMES.get(code, code), "value": value} for code, value in top_aus.items()],
        "moments": moments,
    }


def timeline(rows: list, origin: float, seconds: float, resolution: float = 1.0) -> list:
    """Хронологія з кроком resolution: [t, зона, вираз, говорить(0..1), видно(0/1)] - для смуг у звіті."""
    if not rows:
        return []
    rows = recentre(rows)
    bins = max(1, int(np.ceil(seconds / resolution)))
    buckets = [[] for _ in range(bins)]
    for r in rows:
        index = int((r["ts"] - origin) / resolution)
        if 0 <= index < bins:
            buckets[index].append(r)
    out = []
    for index, bucket in enumerate(buckets):
        if not bucket:
            out.append([round(index * resolution, 2), None, None, 0, 0])
            continue
        seen = [r for r in bucket if r["emotion"] != "немає обличчя"]
        zone = Counter(r["zone"] for r in seen).most_common(1)[0][0] if seen else None
        emotion = Counter(r["emotion"] for r in seen).most_common(1)[0][0] if seen else None
        talk = round(sum(int(r["speaking"] or 0) for r in seen) / max(len(seen), 1), 2)
        out.append([round(index * resolution, 2), zone, emotion, talk, int(bool(seen))])
    return out


def keywords(captions: list, top: int = 12) -> list:
    counter = Counter()
    for row in captions:
        for word in WORD.findall((row.get("text") or "").lower()):
            if word not in STOPWORDS:
                counter[word] += 1
    return [{"word": word, "count": count} for word, count in counter.most_common(top)]


def speech_stats(captions: list, participant_names: dict) -> dict:
    """Хто скільки говорив (за розпізнаною мовою) і темп: слів за хвилину звучання."""
    per = defaultdict(lambda: {"lines": 0, "words": 0, "seconds": 0.0, "fillers": 0})
    for row in captions:
        who = row.get("participant_id") or row.get("speaker") or "?"
        text = (row.get("text") or "").lower()
        words = WORD.findall(text)
        item = per[who]
        item["lines"] += 1
        item["words"] += len(words)
        if row.get("end_ts") and row.get("ts"):
            item["seconds"] += max(0.0, float(row["end_ts"]) - float(row["ts"]))
        item["fillers"] += sum(text.count(f" {f} ") for f in FILLERS)
    result = {}
    for who, item in per.items():
        minutes = item["seconds"] / 60
        result[who] = {"name": participant_names.get(who, who), **item,
                       "wpm": round(item["words"] / minutes) if minutes > 0.2 else None}
    return result
