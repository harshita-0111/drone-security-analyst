"""Evidence snapshots: the clearest crop of the object behind each alert in a real clip.

For an alert tied to a tracked object we pick that track's largest box (sharpest, closest view)
and crop it with padding; for scene-level alerts (e.g. emergency vehicles) we save the frame.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

from .index import FrameIndex
from .models import to_sec
from .video import Obs


def _grab(video: str, t: float):
    import cv2
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_MSEC, max(t, 0) * 1000)
    ok, img = cap.read()
    cap.release()
    return img if ok else None


def make_snapshots(ix: FrameIndex, video: str, obs: List[Obs], cfg: dict, duration: float,
                   out_dir: str, rel_to: str | None = None) -> int:
    import cv2
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    start, scale = to_sec(cfg["start_ts"]), cfg.get("time_scale", 1.0)
    keys = {e["entity_id"]: e.get("track_key") for e in ix.entities()}
    n = 0
    for a in ix.alerts():
        t = (a["ts_sec"] - start) / scale
        if not (-1e-6 <= t <= duration + 1e-6):
            continue
        img, tk = None, keys.get(a["entity_id"] or "")
        if tk and tk.startswith(cfg["name"] + "-"):
            tid = int(tk.rsplit("-", 1)[1])
            track = [o for o in obs if o.track_id == tid]
            if track:
                best = max(track, key=lambda o: (o.box[2] - o.box[0]) * (o.box[3] - o.box[1]))
                frame = _grab(video, best.t)
                if frame is not None:
                    x1, y1, x2, y2 = best.box
                    pw, ph = int((x2 - x1) * .6) + 20, int((y2 - y1) * .4) + 20
                    H, W = frame.shape[:2]
                    img = frame[max(0, y1 - ph):min(H, y2 + ph), max(0, x1 - pw):min(W, x2 + pw)]
                    cv2.rectangle(img, (min(pw, x1), min(ph, y1)),
                                  (min(pw, x1) + x2 - x1, min(ph, y1) + y2 - y1), (0, 140, 255), 2)
        if img is None:
            img = _grab(video, t)
        if img is None or not img.size:
            continue
        if img.shape[1] > 720:
            img = cv2.resize(img, (720, int(img.shape[0] * 720 / img.shape[1])))
        path = out / f"alert_{a['id']}.jpg"
        cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        ix.set_snapshot(a["id"], str(path.relative_to(rel_to)) if rel_to else str(path))
        n += 1
    return n
