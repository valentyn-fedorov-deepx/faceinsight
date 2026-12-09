"""Наскрізна перевірка сервісу без Chrome: сесія -> кадри з реального відео -> субтитри -> звіт.

Запуск (сервер має вже працювати): python smoke_test.py [--port 8750] [--frames 12]
"""
import argparse
import base64
import json
import time
import urllib.request
from pathlib import Path

import cv2
from natsort import natsorted

FRAMES_DIR = Path("/root/work/self/self02hq/image")


def call(port: int, path: str, payload: dict | None = None) -> dict:
    url = f"http://127.0.0.1:{port}{path}"
    if payload is None:
        with urllib.request.urlopen(url) as response:
            return json.loads(response.read())
    request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8750)
    ap.add_argument("--frames", type=int, default=12)
    args = ap.parse_args()

    print("health:", call(args.port, "/health"))
    session = call(args.port, "/api/session/start", {
        "meet_id": "smoke-test", "title": "Перевірка конвеєра", "consent_mode": "self",
        "participants": [{"id": "self", "name": "Валентин", "consent": True}]})
    session_id = session["session_id"]
    print("сесія:", session_id)

    paths = natsorted(FRAMES_DIR.glob("*.png"))[-args.frames * 10::10][:args.frames]
    started = time.time()
    emotions = []
    for index, path in enumerate(paths):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        ok, buffer = cv2.imencode(".jpg", cv2.resize(image, (320, 320)), [cv2.IMWRITE_JPEG_QUALITY, 80])
        assert ok
        result = call(args.port, "/api/frame", {
            "session_id": session_id, "participant_id": "self", "ts": (time.time() + index * 0.2) * 1000,
            "image": "data:image/jpeg;base64," + base64.b64encode(buffer).decode()})
        emotions.append(result.get("emotion"))
    elapsed = (time.time() - started) / max(len(paths), 1)
    print(f"кадрів {len(paths)}, у середньому {elapsed * 1000:.0f} мс на кадр (включно з HTTP)")
    print("емоції:", emotions)

    for speaker, text in (("Валентин", "Привіт, починаємо зустріч про аналіз облич"),
                          ("Колега", "Так, цікавить реальний час і звіт після зустрічі"),
                          ("Валентин", "Покажу панель з емоціями та напрямком погляду")):
        call(args.port, "/api/caption", {"session_id": session_id, "ts": time.time() * 1000,
                                         "speaker": speaker, "text": text})

    live = call(args.port, "/api/live?session_id=" + session_id)
    print("жива зведення:", json.dumps(live, ensure_ascii=False)[:400])
    stop = call(args.port, "/api/session/stop", {"session_id": session_id})
    print("звіт:", f"http://127.0.0.1:{args.port}{stop['report']}")
    with urllib.request.urlopen(f"http://127.0.0.1:{args.port}{stop['report']}") as response:
        html = response.read().decode()
    Path("/mnt/g/faceinsight/data/last_report.html").write_text(html, encoding="utf-8")
    print("SMOKE_OK, довжина звіту:", len(html))


if __name__ == "__main__":
    main()
