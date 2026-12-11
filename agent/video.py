"""Video mode: real clip -> YOLO + ByteTrack -> the same Frame objects the sim produces.

Split in two so it is testable without a GPU / weights:
  * build_frames()  pure logic: track observations -> Frame captions (+ telemetry)
  * run_tracker()   thin wrapper around ultralytics YOLO + ByteTrack (lazy import)

Captions use the same ';'-separated grammar as the simulator, plus a hidden
'#<clip>-<track_id>' marker so entity memory can use the tracker identity.
"""
from __future__ import annotations

import json
import os
import urllib.request
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional

from .models import Frame, Telemetry, from_sec, to_sec

ROOT = Path(__file__).resolve().parent.parent
COCO_KEEP = {"person": "person", "car": "car", "truck": "truck", "bus": "bus",
             "motorcycle": "motorcycle", "bicycle": "bicycle"}
MIN_TRACK_OBS = 3            # ignore tracks seen in fewer frames (flicker)
MAX_PERSON_CLAUSES = 6       # keep captions readable in crowded scenes
MOVE_THRESH = 0.35           # displacement / bbox size over the motion window


@dataclass
class Obs:
    t: float                 # seconds into the clip
    track_id: int
    cls: str                 # COCO class name
    box: tuple               # x1, y1, x2, y2 (pixels)
    color: Optional[str] = None


def color_name(b: float, g: float, r: float) -> str:
    import colorsys
    h, s, v = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
    h *= 360
    if v < 0.22:
        return "black"
    if s < 0.18:
        return "white" if v > 0.72 else ("silver" if v > 0.5 else "grey")
    if 15 <= h < 50 and s < 0.4 and v > 0.6:
        return "beige"
    if h < 15 or h >= 345:
        return "red"
    if h < 45:
        return "orange" if v > 0.5 else "brown"
    if h < 70:
        return "yellow"
    if h < 170:
        return "green"
    if h < 260:
        return "blue"
    return "maroon" if v < 0.5 else "red"


def _disp(hist: List[Obs], t: float, window: float = 2.0):
    """(dx, dy, size) of a track's centre over the window, or None."""
    pts = [o for o in hist if t - window <= o.t <= t]
    if len(pts) < 2:
        return None
    a, b = pts[0], pts[-1]
    ca = ((a.box[0] + a.box[2]) / 2, (a.box[1] + a.box[3]) / 2)
    cb = ((b.box[0] + b.box[2]) / 2, (b.box[1] + b.box[3]) / 2)
    size = max(b.box[2] - b.box[0], b.box[3] - b.box[1], 1)
    return cb[0] - ca[0], cb[1] - ca[1], size


def _median(v):
    v = sorted(v)
    return v[len(v) // 2] if v else 0.0


def _camera_motion(hists, t: float, window: float = 2.0):
    """Median displacement of every track = the drone's own motion (global shift)."""
    ds = [d for d in (_disp(h, t, window) for h in hists) if d]
    if len(ds) < 4:                      # too few tracks to trust a median
        return 0.0, 0.0
    return _median([d[0] for d in ds]), _median([d[1] for d in ds])


def _motion(hist: List[Obs], t: float, cam=(0.0, 0.0), window: float = 2.0) -> float:
    d = _disp(hist, t, window)
    if not d:
        return 0.0
    dx, dy = d[0] - cam[0], d[1] - cam[1]
    return ((dx * dx + dy * dy) ** 0.5) / d[2]


def build_frames(obs: List[Obs], cfg: dict, duration: float,
                 vlm: Optional[Callable[[float], str]] = None,
                 start_frame_id: int = 1) -> List[Frame]:
    """One Frame per `emit_every` seconds of video, on a (possibly time-lapsed) clock."""
    clip = cfg["name"]
    scale = cfg.get("time_scale", 1.0)
    step = cfg.get("emit_every", 1.0)
    start = to_sec(cfg["start_ts"])
    zone = cfg["zone"]
    keyframe_text = cfg.get("keyframe_captions", {})
    hist: Dict[int, List[Obs]] = defaultdict(list)
    for o in sorted(obs, key=lambda o: o.t):
        hist[o.track_id].append(o)
    min_obs = cfg.get("min_track_obs", MIN_TRACK_OBS)
    move_thresh = cfg.get("move_thresh", MOVE_THRESH)
    valid = {tid for tid, h in hist.items() if len(h) >= min_obs}

    frames, fid, t = [], start_frame_id, 0.0
    while t <= duration + 1e-6:
        clauses, n_parked, n_people = [], 0, 0
        cam = _camera_motion([hist[i] for i in valid], t, cfg.get("motion_window", 2.0))
        for tid in valid:
            h = hist[tid]
            seen = [o for o in h if t - step < o.t <= t]
            if not seen:
                continue
            cur = seen[-1]
            moving = _motion(h, t, cam, cfg.get("motion_window", 2.0)) > move_thresh
            col = cur.color or ""
            if cur.cls == "person":
                n_people += 1
                if len([c for c in clauses if c.startswith("person")]) >= MAX_PERSON_CLAUSES:
                    continue
                act = "walking" if moving else "standing"
                clauses.append(f"person in {col} top {act} #{clip}-{tid}".replace("in  top", "in top"))
            else:
                if not moving:
                    n_parked += 1      # parked cars are counted, not logged one by one
                    continue
                clauses.append(f"{col} {COCO_KEEP.get(cur.cls, cur.cls)} driving #{clip}-{tid}".strip())
        # keyframe text: manual override from config, else the VLM hook
        key = str(int(t))
        extra = keyframe_text.get(key) or (vlm(t) if vlm and int(t) % cfg.get("vlm_every", 5) == 0 else "")
        if extra:
            clauses.append(extra)
        clauses.append(f"occupancy {n_parked} parked vehicles, {n_people} people")
        ts = from_sec(int(start + t * scale))
        frames.append(Frame(fid, ts, "; ".join(clauses),
                            Telemetry(ts, zone, cfg.get("lat", 0.0), cfg.get("lon", 0.0),
                                      cfg.get("alt_m", 40.0), 0.0, cfg.get("battery_pct", 80.0)),
                            source="video"))
        fid += 1
        t += step
    return frames


# ---------------------------------------------------------------- YOLO + ByteTrack
def run_tracker(video: str, model: str = "yolo11s.pt", imgsz: int = 1280,
                conf: float = 0.25, stride: int = 1,
                progress: Optional[Callable[[float], None]] = None) -> tuple[List[Obs], float]:
    import cv2
    from ultralytics import YOLO
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 12.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    yolo = YOLO(model)
    names = yolo.names
    obs: List[Obs] = []
    for i, r in enumerate(yolo.track(source=video, stream=True, persist=True, imgsz=imgsz,
                                     conf=conf, tracker="bytetrack.yaml", verbose=False,
                                     vid_stride=stride)):
        if progress and n and i % 5 == 0:
            progress(min(i * stride / n, 1.0))
        if r.boxes is None or r.boxes.id is None:
            continue
        t = i * stride / fps
        img = r.orig_img
        for box, tid, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.id.cpu().numpy(),
                               r.boxes.cls.cpu().numpy()):
            cls = names[int(c)]
            if cls not in COCO_KEEP:
                continue
            x1, y1, x2, y2 = [int(v) for v in box]
            # persons: colour of the upper body; vehicles: centre of the box
            w, h = x2 - x1, y2 - y1
            if cls == "person":   # torso only: skip head, legs and the background at the sides
                crop = img[y1 + int(h * .2): y1 + int(h * .5), x1 + int(w * .3): x1 + int(w * .7)]
            else:
                crop = img[y1 + h // 4: y2 - h // 4, x1 + w // 4: x2 - w // 4]
            col = None
            if crop.size:
                import numpy as np
                b, g, rr = np.median(crop.reshape(-1, 3), axis=0)
                col = color_name(b, g, rr)
            obs.append(Obs(t, int(tid), cls, (x1, y1, x2, y2), col))
    return obs, n / fps


# ---------------------------------------------------------------- optional VLM hook
def gemini_caption_fn(video: str, prompt: str | None = None) -> Optional[Callable[[float], str]]:
    """Returns f(t_sec)->short caption using Gemini, or None if no API key is set."""
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return None
    import base64
    import cv2
    model = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
    prompt = prompt or ("List only notable security-relevant items in this drone frame as a "
                        "short phrase (e.g. 'police SUV with flashing lights', 'ambulance'). "
                        "Reply with an empty string if nothing notable. Max 12 words.")

    def fn(t: float) -> str:
        cap = cv2.VideoCapture(video)
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, img = cap.read()
        cap.release()
        if not ok:
            return ""
        img = cv2.resize(img, (960, int(img.shape[0] * 960 / img.shape[1])))
        b64 = base64.b64encode(cv2.imencode(".jpg", img)[1].tobytes()).decode()
        body = {"contents": [{"parts": [{"text": prompt},
                {"inline_data": {"mime_type": "image/jpeg", "data": b64}}]}]}
        req = urllib.request.Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}",
            data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                out = json.load(resp)
            return out["candidates"][0]["content"]["parts"][0]["text"].strip().lower()[:120]
        except Exception:
            return ""
    return fn
