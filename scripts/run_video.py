"""Run real clips through YOLO + ByteTrack, then through the same agent as the sim.

    pip install ultralytics opencv-python
    python scripts/run_video.py                       # all clips in config/clips.json
    python scripts/run_video.py --clip emergency --db data/video.db
Tracks are cached in data/tracks/<clip>.json so reruns skip the (slow) detector.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.pipeline import DroneSecurityAgent  # noqa: E402
from agent.video import Obs, build_frames, gemini_caption_fn, run_tracker  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default=None)
    ap.add_argument("--db", default=str(ROOT / "data" / "video.db"))
    ap.add_argument("--model", default="yolo11s.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    args = ap.parse_args()

    clips = json.loads((ROOT / "config" / "clips.json").read_text())["clips"]
    if args.clip:
        clips = [c for c in clips if c["name"] == args.clip]
    Path(args.db).unlink(missing_ok=True)
    (ROOT / "data" / "tracks").mkdir(exist_ok=True, parents=True)
    agent = DroneSecurityAgent(db_path=args.db)

    next_id = 1
    for cfg in sorted(clips, key=lambda c: c["start_ts"]):
        video = str(ROOT / cfg["video"])
        cache = ROOT / "data" / "tracks" / f"{cfg['name']}.json"
        if cache.exists():
            d = json.loads(cache.read_text())
            obs = [Obs(o[0], o[1], o[2], tuple(o[3]), o[4]) for o in d["obs"]]
            duration = d["duration"]
        else:
            print(f"[{cfg['name']}] detecting + tracking ...")
            obs, duration = run_tracker(video, args.model, args.imgsz)
            cache.write_text(json.dumps({"duration": duration,
                                         "obs": [[o.t, o.track_id, o.cls, o.box, o.color] for o in obs]}))
        frames = build_frames(obs, cfg, duration, vlm=gemini_caption_fn(video), start_frame_id=next_id)
        next_id += len(frames)
        print(f"\n=== {cfg['name']}: {len(obs)} detections, {len(frames)} frames ===")
        agent.run(frames, verbose=True)

    print("\nSTATS", agent.index.stats())


if __name__ == "__main__":
    main()
