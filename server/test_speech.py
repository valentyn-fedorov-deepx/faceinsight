"""Перевірка розпізнавання мови з прив'язкою до того, хто говорив.

Імітує зустріч: кадри двох учасників (один «говорить», другий мовчить) і шматок звуку.
Очікуємо, що репліка дістанеться тому, хто в цей час рухав ротом.
Запуск (сервер має працювати): python test_speech.py
"""
import base64
import json
import subprocess
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

PORT = 8750
VIDEO = "/root/work/self/self02/self02.mp4"


def call(path, payload=None, raw=None, headers=None):
    url = f"http://127.0.0.1:{PORT}{path}"
    if raw is not None:
        request = urllib.request.Request(url, data=raw, headers=headers or {})
    elif payload is None:
        request = urllib.request.Request(url)
    else:
        request = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                         headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request) as response:
        return json.loads(response.read())


session = call("/api/session/start", {"meet_id": "asr-test", "title": "Перевірка мови",
                                      "consent_mode": "all-consented",
                                      "participants": [{"id": "p1", "name": "Доповідач", "consent": True},
                                                       {"id": "p2", "name": "Слухач", "consent": True}]})
session_id = session["session_id"]
print("сесія:", session_id)

# Кадри мають покривати той самий проміжок, що й звук (18 секунд), інакше прив'язувати нема до чого.
# p1 отримує кадри з ділянки, де людина говорить, p2 - з ділянки, де мовчить.
all_frames = sorted(Path("/root/work/self/self02hq/image").glob("*.png"))
tracks = {"p1": all_frames[900:1620:10], "p2": all_frames[60:780:10]}


def encode(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    ok, buffer = cv2.imencode(".jpg", cv2.resize(image, (320, 320)), [cv2.IMWRITE_JPEG_QUALITY, 80])
    return "data:image/jpeg;base64," + base64.b64encode(buffer).decode()


now = time.time()
говорили = {}
for person, paths in tracks.items():
    for index, path in enumerate(paths[:72]):
        result = call("/api/frame", {"session_id": session_id, "participant_id": person,
                                     "ts": (now + index * 0.25) * 1000, "image": encode(path)})
        говорили[person] = говорили.get(person, 0) + int(bool((result.get("signals") or {}).get("говорить")))
print("кадрів із рухом рота:", говорили)

wav = Path("/tmp/asr_test.wav")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", "30", "-t", "18", "-i", VIDEO,
                "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)], check=True)
started = time.time()
result = call("/api/audio", raw=wav.read_bytes(),
              headers={"Content-Type": "audio/wav", "X-Session-Id": session_id, "X-Source": "tab",
                       "X-Offset": str(now)})
print(f"розпізнано за {time.time() - started:.1f} с, реплік: {len(result.get('репліки', []))}")
for item in result.get("репліки", []):
    print(f"  [{item['початок'] - now:5.1f}-{item['кінець'] - now:5.1f}] {item['текст']}")

live = call(f"/api/live?session_id={session_id}")
print("у сесії записано реплік:", live.get("реплік"))
for line in live.get("останні репліки", []):
    print(f"  {line['speaker']}: {line['text'][:70]}")
print("SPEECH_OK")
