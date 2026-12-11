import json, collections, sys
from pathlib import Path
from PIL import Image, ImageDraw

root = Path.home() / "flytbase/data/visdrone"
d = json.load(open(root / "samples.json"))
samples = d["samples"] if isinstance(d, dict) else d

scenes = collections.defaultdict(list)
for s in samples:
    scenes[s["scene_id"]].append(s)

CARS = {"car", "van", "truck", "bus"}
rows = []
for sid, fr in scenes.items():
    fr.sort(key=lambda x: x["frame_number"])
    n = len(fr)
    cars = sum(sum(1 for x in f["detections"] if x["label"] in CARS) for f in fr) / n
    peds = sum(sum(1 for x in f["detections"] if x["label"] in ("pedestrian", "people")) for f in fr) / n
    tracks = len({x["index"] for f in fr for x in f["detections"]})
    rows.append((sid, n, cars, peds, tracks,
                 (fr[0].get("time_of_day") or {}).get("label"),
                 (fr[0].get("scene_type") or {}).get("label"),
                 fr[0].get("language", "")))

rows.sort(key=lambda r: -min(r[2], r[3]))
print(f"{len(scenes)} scenes, {len(samples)} frames\n")
print(f"{'scene_id':<22}{'frames':>7}{'cars/f':>8}{'peds/f':>8}{'tracks':>8}  time / type")
for r in rows:
    print(f"{r[0]:<22}{r[1]:>7}{r[2]:>8.1f}{r[3]:>8.1f}{r[4]:>8}  {r[5]} / {r[6]}")
print("\nTop 5 descriptions:")
for r in rows[:5]:
    print(f" - {r[0]}: {r[7]}")

COL = {"car": "red", "van": "orange", "truck": "yellow", "bus": "magenta",
       "pedestrian": "cyan", "people": "lime"}
out = root.parent / "preview"
out.mkdir(exist_ok=True)
for r in rows[:5]:
    fr = scenes[r[0]]
    picks = [fr[0], fr[len(fr) // 2], fr[-1]]
    tiles = []
    for f in picks:
        im = Image.open(root / f["filepath"]).convert("RGB")
        W, H = im.size
        dr = ImageDraw.Draw(im)
        for x in f["detections"]:
            bx, by, bw, bh = x["bounding_box"]
            dr.rectangle([bx*W, by*H, (bx+bw)*W, (by+bh)*H],
                         outline=COL.get(x["label"], "white"), width=3)
        im.thumbnail((640, 640))
        tiles.append(im)
    sheet = Image.new("RGB", (sum(t.width for t in tiles), max(t.height for t in tiles)))
    x0 = 0
    for t in tiles:
        sheet.paste(t, (x0, 0)); x0 += t.width
    sheet.save(out / f"{r[0]}.jpg")
print(f"\nPreviews saved in {out}")
