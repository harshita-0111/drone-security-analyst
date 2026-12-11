"""Render an annotated copy of a clip: boxes + track IDs, a live HUD and alert banners.

Uses the cached tracker output (data/tracks/<clip>.json) and the alerts already stored in
the index, so what you see is exactly what the agent produced.
"""
from __future__ import annotations

import shutil
import subprocess
from collections import defaultdict
from typing import Dict, List, Tuple

from .models import from_sec, to_sec
from .video import MIN_TRACK_OBS, MOVE_THRESH, Obs, _camera_motion, _motion

SEV_BGR = {"CRITICAL": (60, 40, 215), "HIGH": (54, 96, 244), "MEDIUM": (23, 163, 232),
           "LOW": (112, 159, 76), "INFO": (120, 120, 120)}
PERSON, MOVING, PARKED = (240, 200, 60), (0, 140, 255), (170, 170, 170)   # BGR


def alert_windows(alerts: List[dict], cfg: dict, duration: float, hold: float = 3.0):
    """[(t_start, t_end, severity, text)] in video seconds for alerts inside this clip."""
    start, scale = to_sec(cfg["start_ts"]), cfg.get("time_scale", 1.0)
    out = []
    for a in alerts:
        t = (a["ts_sec"] - start) / scale
        if -1e-6 <= t <= duration + 1e-6:
            out.append((max(t, 0.0), min(t + hold, duration), a["severity"],
                        f"{a['severity']}: {a['message']}"))
    return out


def render(video: str, obs: List[Obs], cfg: dict, alerts: List[dict], out_path: str,
           duration: float | None = None) -> str:
    import cv2
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 12.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = duration if duration is not None else n / fps
    wins = alert_windows(alerts, cfg, duration)

    hist: Dict[int, List[Obs]] = defaultdict(list)
    for o in obs:
        hist[o.track_id].append(o)
    min_obs = cfg.get("min_track_obs", MIN_TRACK_OBS)
    thresh = cfg.get("move_thresh", MOVE_THRESH)
    window = cfg.get("motion_window", 2.0)
    valid = {t for t, h in hist.items() if len(h) >= min_obs}
    by_frame: Dict[int, List[Obs]] = defaultdict(list)
    for t in valid:
        h = sorted(hist[t], key=lambda o: o.t)
        for a, b in zip(h, h[1:] + [None]):
            f0 = round(a.t * fps)
            f1 = round(b.t * fps) if b and b.t - a.t <= 0.6 else f0 + 1
            for f in range(f0, max(f1, f0 + 1)):
                by_frame[f].append(a)
    all_h = [hist[t] for t in valid]

    tmp = out_path + ".raw.mp4"
    vw = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    start, scale = to_sec(cfg["start_ts"]), cfg.get("time_scale", 1.0)
    s = max(W / 1920, 0.6)
    for i in range(n):
        ok, img = cap.read()
        if not ok:
            break
        t = i / fps
        cam = _camera_motion(all_h, t, window)
        people = parked = driving = 0
        for o in by_frame.get(i, []):
            x1, y1, x2, y2 = o.box
            if o.cls == "person":
                col, people = PERSON, people + 1
                tag = f"person #{o.track_id}"
            else:
                mv = _motion(hist[o.track_id], t, cam, window) > thresh
                col = MOVING if mv else PARKED
                driving, parked = driving + mv, parked + (not mv)
                tag = f"{o.cls} #{o.track_id}" + (" moving" if mv else "")
            cv2.rectangle(img, (x1, y1), (x2, y2), col, max(2, int(3 * s)))
            if o.cls == "person" or col == MOVING:     # label people + movers only, keep it readable
                cv2.putText(img, tag, (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5 * s + 0.2, col, 1 if s < 1 else 2, cv2.LINE_AA)
        # HUD
        sim = from_sec(int(start + t * scale))
        hud = f"SIM {sim}   people {people}   parked vehicles {parked}   moving vehicles {driving}"
        cv2.rectangle(img, (0, 0), (W, int(46 * s) + 8), (20, 20, 20), -1)
        cv2.putText(img, hud, (14, int(32 * s) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s + 0.2,
                    (255, 255, 255), 2, cv2.LINE_AA)
        # alert banner
        live = [w for w in wins if w[0] <= t <= w[1]]
        for k, (a, b, sev, text) in enumerate(live[:2]):
            y = H - int((60 + 56 * k) * s)
            cv2.rectangle(img, (0, y), (W, y + int(50 * s)), SEV_BGR.get(sev, (90, 90, 90)), -1)
            cv2.putText(img, text[:110], (14, y + int(34 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.75 * s + 0.15, (255, 255, 255), 2, cv2.LINE_AA)
        vw.write(img)
    cap.release()
    vw.release()

    if shutil.which("ffmpeg"):     # browsers need H.264
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", tmp, "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", "-crf", "24", "-preset", "veryfast",
                        "-movflags", "+faststart", out_path], check=True)
        import os
        os.remove(tmp)
    else:
        import os
        os.replace(tmp, out_path)
    return out_path
