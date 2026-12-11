"""Build data/demo.db: simulated day + any real clips whose tracks are cached, on one timeline.

    python scripts/build_demo.py
Run scripts/run_video.py first (it caches tracks in data/tracks/) to include real clips.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.pipeline import DroneSecurityAgent  # noqa: E402
from agent.simulator import generate_day  # noqa: E402
from agent.video import Obs, build_frames  # noqa: E402


def load_frames():
    frames = list(generate_day())
    used = []
    for cfg in json.loads((ROOT / "config" / "clips.json").read_text())["clips"]:
        cache = ROOT / "data" / "tracks" / f"{cfg['name']}.json"
        if not cache.exists():
            continue
        d = json.loads(cache.read_text())
        obs = [Obs(o[0], o[1], o[2], tuple(o[3]), o[4]) for o in d["obs"]]
        frames += build_frames(obs, cfg, d["duration"])
        used.append(cfg["name"])
    frames.sort(key=lambda f: (f.sec, f.source != "sim"))
    for i, f in enumerate(frames, start=1):
        f.frame_id = i
    return frames, used


def build(db_path: str):
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    Path(db_path).unlink(missing_ok=True)
    frames, used = load_frames()
    agent = DroneSecurityAgent(db_path=db_path)
    agent.run(frames)
    return agent, used


if __name__ == "__main__":
    agent, used = build(str(ROOT / "data" / "demo.db"))
    print("clips included:", used or "none (sim only)")
    print(agent.index.stats())
