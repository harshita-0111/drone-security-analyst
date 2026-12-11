"""Simulated drone feed: text frames + aligned telemetry for one day.

generate_day()        scripted, deterministic day used for the demo and tests
generate_random_day() randomised day used for fuzz / dynamic-input tests
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import List, Optional, Tuple

from .models import Frame, Telemetry, from_sec, to_sec

ROOT = Path(__file__).resolve().parent.parent
SITE = json.loads((ROOT / "config" / "site.json").read_text())
ZONES = SITE["zones"]
PATROL_ZONES = ["main_gate", "parking", "garage", "backyard", "perimeter_fence",
                "warehouse", "driveway"]

# (start, zone/caption list, battery_start, drain_per_frame)
Shot = Tuple[str, str]  # (zone, caption)


def _telemetry(rng, ts, zone, battery) -> Telemetry:
    z = ZONES[zone]
    return Telemetry(ts=ts, zone=zone,
                     lat=round(z["lat"] + rng.uniform(-2e-5, 2e-5), 6),
                     lon=round(z["lon"] + rng.uniform(-2e-5, 2e-5), 6),
                     alt_m=round(rng.uniform(30, 45), 1),
                     heading_deg=round(rng.uniform(0, 360), 1),
                     battery_pct=round(battery, 1))


def _sortie(start: str, shots: List[Shot], battery: float = 95.0,
            drain: float = 1.0, step: int = 30):
    out = []
    for i, (zone, cap) in enumerate(shots):
        out.append((to_sec(start) + i * step, zone, cap, battery - i * drain))
    return out


def _patrol_caption(h: int, zone: str) -> str:
    if zone == "parking" and (h < 7 or h >= 19):
        return "white Maruti Swift parked in parking lot; no people"
    quiet = {"main_gate": "main gate closed; no activity",
             "parking": "parking lot quiet; no people or moving vehicles",
             "garage": "garage door closed; no activity",
             "backyard": "backyard empty; no activity",
             "perimeter_fence": "perimeter fence intact; no activity",
             "warehouse": "warehouse shutter closed; no activity",
             "driveway": "driveway clear; no activity"}
    return quiet[zone]


def generate_day(seed: int = 7) -> List[Frame]:
    rng = random.Random(seed)
    rows = []

    # hourly patrol (skip hours covered by scripted sorties)
    for h in range(1, 24):
        if h == 12:
            continue
        zone = PATROL_ZONES[h % len(PATROL_ZONES)]
        rows.append((h * 3600, zone, _patrol_caption(h, zone), 95.0))

    # A: midnight loiterer at main gate
    hoodie = "person in dark hoodie standing near main gate"
    rows += _sortie("00:00:30", [
        ("main_gate", "main gate closed; street light on; no activity"),
        ("main_gate", hoodie),
        ("main_gate", hoodie + ", looking through the bars"),
        ("main_gate", hoodie),
        ("main_gate", hoodie + ", checking phone"),
        ("main_gate", hoodie),
        ("main_gate", hoodie + ", looking through the bars"),
        ("main_gate", hoodie),
        ("main_gate", hoodie),
        ("main_gate", "person in dark hoodie walking away from main gate"),
        ("main_gate", "main gate closed; no activity"),
    ], battery=88, drain=1.0)

    # B: 02:28 perimeter breach, drone already low on charge
    jacket = "person in black jacket"
    rows += _sortie("02:28:00", [
        ("perimeter_fence", "perimeter fence, north side; no activity"),
        ("perimeter_fence", f"{jacket} walking along perimeter fence"),
        ("perimeter_fence", f"{jacket} climbing perimeter fence"),
        ("perimeter_fence", f"{jacket} crouching inside perimeter fence"),
        ("backyard", f"{jacket} running across backyard carrying bag"),
        ("backyard", f"{jacket} running toward warehouse"),
        ("warehouse", f"{jacket} standing at warehouse door"),
        ("warehouse", f"{jacket} standing at warehouse door, trying the lock"),
        ("warehouse", f"{jacket} standing at warehouse door"),
    ], battery=31, drain=1.5)

    # C: resident leaves
    rows += _sortie("07:30:00", [("main_gate", "white Maruti Swift exiting through main gate")])

    # D: blue F150 morning visit
    rows += _sortie("09:14:00", [
        ("main_gate", "blue Ford F150 pickup truck entering through main gate"),
        ("driveway", "blue Ford F150 pickup truck driving toward garage"),
        ("garage", "blue Ford F150 pickup truck parked at garage; "
                   "man in grey shirt walking from truck to office"),
    ])
    rows += _sortie("12:00:00", [("garage", "blue Ford F150 pickup truck parked at garage")])
    rows += _sortie("12:30:00", [
        ("garage", "blue Ford F150 pickup truck leaving garage"),
        ("main_gate", "blue Ford F150 pickup truck exiting through main gate"),
    ])

    # E: daytime delivery (should NOT alert)
    rows += _sortie("14:05:00", [
        ("main_gate", "yellow Tata Ace van entering through main gate; "
                      "delivery person in orange uniform"),
        ("warehouse", "yellow Tata Ace van parked; delivery person in orange uniform "
                      "carrying boxes to warehouse"),
    ], step=60)
    rows += _sortie("14:12:00", [("main_gate", "yellow Tata Ace van exiting through main gate")])

    # F: resident returns
    rows += _sortie("18:45:00", [("main_gate", "white Maruti Swift entering through main gate")])

    # G: 23:40 F150 returns at night with the midnight loiterer
    rows += _sortie("23:40:00", [
        ("main_gate", "blue Ford F150 pickup truck entering through main gate, headlights off"),
        ("garage", "blue Ford F150 pickup truck parked at garage; "
                   "person in dark hoodie walking toward warehouse"),
        ("garage", "person in dark hoodie standing near garage"),
        ("garage", "person in dark hoodie standing near garage"),
        ("garage", "person in dark hoodie standing near garage"),
        ("main_gate", "blue Ford F150 pickup truck exiting through main gate"),
    ], step=60)

    rows.sort(key=lambda r: r[0])
    frames = []
    for i, (sec, zone, cap, batt) in enumerate(rows, start=1):
        ts = from_sec(sec)
        frames.append(Frame(frame_id=i, ts=ts, caption=cap,
                            telemetry=_telemetry(rng, ts, zone, batt)))
    return frames


# ---------------- randomised day for dynamic-input tests ----------------
_PERSON_CLOTHES = ["red jacket", "blue shirt", "grey hoodie", "white kurta", "green vest"]
_VEHICLES = ["red car", "silver Toyota Innova", "white van", "black Mahindra Bolero",
             "green truck", "blue motorcycle"]
_P_ACTIONS = ["walking", "standing", "running", "climbing", "carrying bag", "crouching"]
_V_ACTIONS = ["entering through", "exiting through", "parked at", "driving on"]


def generate_random_day(seed: int = 0, n_frames: int = 150) -> List[Frame]:
    rng = random.Random(seed)
    secs = sorted(rng.sample(range(0, 86400), n_frames))
    frames = []
    for i, sec in enumerate(secs, start=1):
        zone = rng.choice(list(ZONES))
        clauses = []
        for _ in range(rng.choice([0, 1, 1, 2])):
            if rng.random() < 0.5:
                clauses.append(f"person in {rng.choice(_PERSON_CLOTHES)} "
                               f"{rng.choice(_P_ACTIONS)} near {ZONES[zone]['name']}")
            else:
                clauses.append(f"{rng.choice(_VEHICLES)} {rng.choice(_V_ACTIONS)} "
                               f"{ZONES[zone]['name']}")
        cap = "; ".join(clauses) or "no activity"
        ts = from_sec(sec)
        frames.append(Frame(frame_id=i, ts=ts, caption=cap,
                            telemetry=_telemetry(rng, ts, zone, rng.uniform(10, 100))))
    return frames


def export_text(frames: List[Frame], path: Path) -> None:
    """Write the feed in the assignment's plain-text style."""
    lines = []
    for f in frames:
        lines.append(f"Frame {f.frame_id}: {f.caption}")
        lines.append(f"Time {f.ts}, location: {ZONES[f.telemetry.zone]['name']}, "
                     f"alt {f.telemetry.alt_m} m, battery {f.telemetry.battery_pct:.0f}%")
    Path(path).write_text("\n".join(lines) + "\n")
