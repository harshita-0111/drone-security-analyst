"""Analyse a user-uploaded clip end to end: shrink -> YOLO+ByteTrack -> agent -> annotated video."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Callable, Iterable, Optional

from .pipeline import DEFAULT_RULES, DroneSecurityAgent
from .render import render
from .snapshots import make_snapshots
from .video import build_frames, gemini_caption_fn, run_tracker

MAX_SECONDS = 30


def _shrink(src: str, dst: str) -> None:
    if not shutil.which("ffmpeg"):
        shutil.copy(src, dst)
        return
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-t", str(MAX_SECONDS),
                    "-vf", "scale='min(1280,iw)':-2", "-r", "12", "-an", "-c:v", "libx264",
                    "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", dst], check=True)


def analyse_clip(src: str, work_dir: str, start_ts: str, zone: str,
                 categories: Iterable[str], time_scale: float = 6.0,
                 progress: Optional[Callable[[float, str], None]] = None) -> dict:
    say = progress or (lambda p, m: None)
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    small = work / "clip.mp4"

    say(0.05, "Preparing the video (first 30 s, 1280 px, 12 fps)…")
    _shrink(src, str(small))

    say(0.10, "Finding people and vehicles…")
    obs, duration = run_tracker(str(small), model="yolo11n.pt", imgsz=960, stride=2,
                                progress=lambda f: say(0.10 + 0.6 * f, "Finding people and vehicles…"))

    cats = {c.lower() for c in categories}
    rules = json.loads(Path(DEFAULT_RULES).read_text())
    rules["rules"] = [r for r in rules["rules"] if r.get("category", "security") in cats]
    rules_path = work / "rules.json"
    rules_path.write_text(json.dumps(rules))

    say(0.75, "Building memory and checking rules…")
    cfg = {"name": "upload", "video": str(small), "start_ts": start_ts, "time_scale": time_scale,
           "zone": zone, "emit_every": 1.0, "min_track_obs": 4, "move_thresh": 0.6,
           "motion_window": 2.0}
    frames = build_frames(obs, cfg, duration, vlm=gemini_caption_fn(str(small)))
    db = work / "index.db"
    db.unlink(missing_ok=True)
    agent = DroneSecurityAgent(db_path=str(db), rules_path=rules_path)
    agent.run(frames)

    say(0.85, "Drawing the agent's view…")
    annotated = work / "annotated.mp4"
    render(str(small), obs, cfg, agent.index.alerts(), str(annotated), duration)
    make_snapshots(agent.index, str(small), obs, cfg, duration, str(work / "snapshots"))
    say(1.0, "Done")
    return {"db": str(db), "video": str(annotated), "raw": str(small), "cfg": cfg,
            "duration": duration, "detections": len(obs)}
