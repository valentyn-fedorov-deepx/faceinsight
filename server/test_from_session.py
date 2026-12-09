"""Перевірка шляху «аватар із кадрів самої зустрічі»: кладемо кадри так, як це робить сервер під час
розмови, і просимо зібрати з них відео та запустити збірку.

Запуск (сервер має працювати): python test_from_session.py
"""
import json
import shutil
import urllib.request
from pathlib import Path

import cv2
from natsort import natsorted

SESSION = "testrec"
PARTICIPANT = "p1"
ROOT = Path(__file__).resolve().parents[1]

source = natsorted(Path("/root/work/self/self02hq/image").glob("*.png"))[800:1200:2]
folder = ROOT / "data" / "sessions" / SESSION / PARTICIPANT
shutil.rmtree(folder, ignore_errors=True)
folder.mkdir(parents=True)
for index, path in enumerate(source):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    cv2.imwrite(str(folder / f"{index:06d}.jpg"), cv2.resize(image, (512, 512)),
                [cv2.IMWRITE_JPEG_QUALITY, 92])
print("кадрів покладено:", len(list(folder.glob("*.jpg"))))

request = urllib.request.Request(
    "http://127.0.0.1:8750/api/avatar/from_session",
    data=json.dumps({"session_id": SESSION, "participant_id": PARTICIPANT, "fps": 4}).encode(),
    headers={"Content-Type": "application/json"})
with urllib.request.urlopen(request) as response:
    print("відповідь сервісу:", json.loads(response.read()))
