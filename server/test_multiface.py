"""Перевірка режиму «захоплення вікна»: одна картинка з кількома обличчями -> кілька результатів."""
import base64
import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from natsort import natsorted

paths = natsorted(Path("/root/work/self/self02hq/image").glob("*.png"))
picks = [paths[i] for i in (200, 900, 1500, 2600)]
tiles = [cv2.resize(cv2.imread(str(path), cv2.IMREAD_COLOR), (320, 320)) for path in picks]
grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
ok, buffer = cv2.imencode(".jpg", grid, [cv2.IMWRITE_JPEG_QUALITY, 80])
assert ok

request = urllib.request.Request(
    "http://127.0.0.1:8750/api/frame",
    data=json.dumps({"session_id": "", "participant_id": "екран", "ts": 1, "max_faces": 5,
                     "image": "data:image/jpeg;base64," + base64.b64encode(buffer).decode()}).encode(),
    headers={"Content-Type": "application/json"})
faces = json.loads(urllib.request.urlopen(request).read())["faces"]

print("плиток у сітці: 4, облич знайдено:", len(faces))
for index, face in enumerate(faces, 1):
    position = face["signals"]["позиція"]
    print("  {}: {:14} поза yaw {:6.1f}  погляд {:9} позиція {}".format(
        index, face["emotion"], face["head"]["yaw"], face["gaze"]["zone"], position))
print("MULTIFACE_OK" if len(faces) >= 3 else "MULTIFACE_FAIL")
