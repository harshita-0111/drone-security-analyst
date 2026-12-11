"""Text perception: turns a frame caption into structured detections.

Captions are split into clauses on ';'. For each clause the *subject* is the
earliest object mention (person word, known make, or vehicle word), so
"man in grey shirt walking from truck" is a person, not a truck.
In video mode the VLM is prompted to emit the same ';'-separated style.
"""
from __future__ import annotations

import re
from typing import List

from .models import Detection, Frame

COLORS = ["blue", "red", "white", "black", "silver", "grey", "gray", "green",
          "yellow", "orange", "brown", "maroon", "dark", "beige"]

# regex -> (canonical make/model, default subtype)
MAKES = {
    r"ford\s*f-?150": ("Ford F150", "truck"),
    r"maruti\s+swift": ("Maruti Swift", "car"),
    r"tata\s+ace": ("Tata Ace", "van"),
    r"toyota\s+innova": ("Toyota Innova", "suv"),
    r"mahindra\s+bolero": ("Mahindra Bolero", "suv"),
    r"honda\s+activa": ("Honda Activa", "motorcycle"),
    r"royal\s+enfield": ("Royal Enfield", "motorcycle"),
}

VEHICLE_WORDS = [
    (r"pickup(?:\s+truck)?", "truck"),
    (r"trucks?|lorry", "truck"),
    (r"vans?|tempo", "van"),
    (r"suvs?|jeep", "suv"),
    (r"cars?|sedan|hatchback", "car"),
    (r"motorcycles?|motorbike|scooter|bike", "motorcycle"),
    (r"bus", "bus"),
]

PERSON_RE = re.compile(
    r"\b(person|man|woman|individual|figure|intruder|guard|people|worker|pedestrian)\b")

ACTIONS = {
    "entering": ["entering", "enters", "entered", "arriving", "pulls in"],
    "exiting": ["exiting", "exits", "leaving", "leaves", "departing"],
    "parked": ["parked", "stationary"],
    "standing": ["standing", "waiting", "stands"],
    "walking": ["walking", "walks", "strolling"],
    "running": ["running", "runs", "fleeing"],
    "climbing": ["climbing", "climbs", "scaling", "jumping over"],
    "crouching": ["crouching", "hiding"],
    "loitering": ["loitering", "lingering"],
    "driving": ["driving", "moving"],
    "carrying": ["carrying"],
}

CLOTHING_RE = re.compile(
    r"\bin (?:an? )?((?:[a-z]+ )?(?:hoodie|jacket|shirt|t-shirt|uniform|kurta|coat|vest|saree|sweater|top))")
CARRY_RE = re.compile(r"\bcarrying (?:an? |some )?([a-z]+)")
TRACK_RE = re.compile(r"#([a-z0-9_]+-\d+)")
NEGATION_RE = re.compile(r"^\s*(no|nothing|empty)\b|\bno activity\b")


def _earliest(patterns, text, start=0):
    """Return (pos, payload) of the earliest regex hit among patterns."""
    best = None
    for pat, payload in patterns:
        m = re.search(rf"\b(?:{pat})\b", text[start:])
        if m and (best is None or m.start() + start < best[0]):
            best = (m.start() + start, payload, m.end() + start)
    return best


def _action(text: str, start: int):
    pats = [(syn, act) for act, syns in ACTIONS.items() for syn in syns]
    hit = _earliest(pats, text, start)
    return hit[1] if hit else None


def parse_clause(clause: str, frame: Frame) -> Detection | None:
    c = clause.strip().lower()
    if not c or NEGATION_RE.search(c) or c.startswith("occupancy"):
        return None

    person = PERSON_RE.search(c)
    make = _earliest([(p, v) for p, v in MAKES.items()], c)
    vword = _earliest(VEHICLE_WORDS, c)

    candidates = []
    if person:
        candidates.append((person.start(), "person"))
    if make:
        candidates.append((make[0], "make"))
    if vword:
        candidates.append((vword[0], "vehicle"))
    if not candidates:
        return None
    pos, kind = min(candidates)

    base = dict(frame_id=frame.frame_id, ts=frame.ts, zone=frame.telemetry.zone)
    tm = TRACK_RE.search(c)
    track_key = tm.group(1) if tm else None

    if kind == "person":
        attrs = {}
        cm = CLOTHING_RE.search(c)
        if cm:
            attrs["clothing"] = cm.group(1)
        cr = CARRY_RE.search(c)
        if cr:
            attrs["carrying"] = cr.group(1)
        color = None
        if "clothing" in attrs:
            color = next((w for w in attrs["clothing"].split() if w in COLORS), None)
        if track_key:
            attrs["track_id"] = track_key
        return Detection(cls="person", subtype="person", color=color,
                         action=_action(c, pos), attrs=attrs, **base)

    # vehicle subject
    make_model, subtype = (make[1] if make and kind == "make" else (None, None))
    vw = _earliest(VEHICLE_WORDS, c, pos)
    if vw:
        subtype = vw[1]
    subtype = subtype or "car"
    prefix = c[:pos].split()
    color = next((w for w in reversed(prefix) if w in COLORS), None)
    attrs = {}
    if "headlights off" in c:
        attrs["headlights_off"] = True
    if track_key:
        attrs["track_id"] = track_key
    return Detection(cls="vehicle", subtype=subtype, color=color,
                     make_model=make_model, action=_action(c, pos),
                     attrs=attrs, **base)


def parse_caption(frame: Frame) -> List[Detection]:
    dets = []
    for clause in frame.caption.split(";"):
        d = parse_clause(clause, frame)
        if d:
            dets.append(d)
    return dets
