"""Make data/annotated/<clip>.mp4 (boxes + HUD + alert banners) for the dashboard.

    python scripts/build_demo.py              # first: so the alerts exist in data/demo.db
    python scripts/render_annotated.py --clip emergency
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agent.index import FrameIndex  # noqa: E402
from agent.render import render  # noqa: E402
from agent.snapshots import make_snapshots  # noqa: E402
from agent.video import Obs  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default=None, help="default: every clip with cached tracks")
    ap.add_argument("--db", default=str(ROOT / "data" / "demo.db"))
    args = ap.parse_args()

    ix = FrameIndex(args.db)
    alerts = ix.alerts()
    out_dir = ROOT / "data" / "annotated"
    out_dir.mkdir(parents=True, exist_ok=True)
    for cfg in json.loads((ROOT / "config" / "clips.json").read_text())["clips"]:
        if args.clip and cfg["name"] != args.clip:
            continue
        cache = ROOT / "data" / "tracks" / f"{cfg['name']}.json"
        if not cache.exists():
            print(f"skip {cfg['name']}: run scripts/run_video.py first")
            continue
        d = json.loads(cache.read_text())
        obs = [Obs(o[0], o[1], o[2], tuple(o[3]), o[4]) for o in d["obs"]]
        out = render(str(ROOT / cfg["video"]), obs, cfg, alerts,
                     str(out_dir / f"{cfg['name']}.mp4"), d["duration"])
        print("wrote", out)
        k = make_snapshots(ix, str(ROOT / cfg["video"]), obs, cfg, d["duration"],
                           str(ROOT / "data" / "snapshots"), rel_to=str(ROOT))
        print(f"  {k} evidence snapshot(s)")


if __name__ == "__main__":
    main()
