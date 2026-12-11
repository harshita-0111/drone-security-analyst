"""Run the simulated day end-to-end and print logs, alerts and sample queries.

    python scripts/run_sim.py                # in-memory
    python scripts/run_sim.py --db data/index.db --export data
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.pipeline import DroneSecurityAgent  # noqa: E402
from agent.simulator import export_text, generate_day  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=":memory:")
    ap.add_argument("--export", default=None, help="folder to write sim_day.txt / .jsonl")
    args = ap.parse_args()

    if args.db != ":memory:":
        Path(args.db).parent.mkdir(parents=True, exist_ok=True)
        Path(args.db).unlink(missing_ok=True)

    frames = generate_day()
    if args.export:
        out = Path(args.export)
        out.mkdir(parents=True, exist_ok=True)
        export_text(frames, out / "sim_day.txt")
        (out / "sim_day.jsonl").write_text("\n".join(json.dumps(f.to_dict()) for f in frames))

    agent = DroneSecurityAgent(db_path=args.db)
    print(f"Processing {len(frames)} frames...\n")
    agent.run(frames, verbose=True)

    idx = agent.index
    print("\n=== STATS ===", idx.stats())
    print("\n=== QUERY: all truck events ===")
    for e in idx.events_for_object("truck"):
        print("  ", e["message"])
    print("\n=== QUERY: frames 00:00-00:06 ===")
    for f in idx.frames_between("00:00", "00:06"):
        print(f"   [{f['ts']}] {f['caption']}")
    print("\n=== QUERY: full-text 'hoodie' ===")
    for f in idx.search("hoodie"):
        print(f"   [{f['ts']}] {f['caption']}")
    print("\n=== ENTITIES ===")
    for e in idx.entities():
        visits = ", ".join(v["enter"][:5] for v in e["visits"])
        flag = " FLAGGED" if e["flagged"] else ""
        known = f" (known: {e['owner']})" if e["known"] else ""
        print(f"   {e['entity_id']}  {e['label']:<28} visits: {visits}{known}{flag}")


if __name__ == "__main__":
    main()
