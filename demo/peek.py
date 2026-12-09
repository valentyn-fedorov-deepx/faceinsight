"""Контактний аркуш: кадр через delay с після кожної позначки частини."""
import bisect
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

part = sys.argv[1]
delay = float(sys.argv[2]) if len(sys.argv) > 2 else 1.5
folder = Path("rec") / part
tape = json.loads((folder / "tape.json").read_text(encoding="utf-8"))
frames = tape["frames"]
stamps = [t for t, _ in frames]
marks = [e for e in tape["events"] if e["type"] == "mark"]
font = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 22)
tiles = []
for mark in marks:
    i = max(0, bisect.bisect_right(stamps, mark["t"] + delay) - 1)  # останній кадр до моменту (статика = той самий)
    im = Image.open(folder / "frames" / frames[i][1]).convert("RGB")
    size = im.size
    im = im.resize((640, 360))
    ImageDraw.Draw(im).text((8, 4), f"{mark['name']} {size[0]}x{size[1]}", fill=(255, 80, 80), font=font)
    tiles.append(im)
cols = 3
rows = (len(tiles) + cols - 1) // cols
sheet = Image.new("RGB", (cols * 640, rows * 360), (0, 0, 0))
for k, tile in enumerate(tiles):
    sheet.paste(tile, ((k % cols) * 640, (k // cols) * 360))
out = folder / f"sheet_{delay:g}.jpg"
sheet.save(out, quality=85)
print(out, len(tiles), "tiles")
