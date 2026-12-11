"""Entity memory: keeps context across the whole video / day.

Each detection is matched to a persistent entity (re-identification by
attributes). The entity tracks visits, dwell in the current zone and its last
state, which is what lets rules say "entered twice today" or "has been at the
gate for 3 minutes".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .models import Detection, hhmm, in_window, to_sec

CONTINUITY_GAP_S = 120     # same zone, gap <= this -> still the same dwell
VISIT_GAP_S = 1800         # unseen longer than this -> next sighting is a new visit
RESIGHT_EVENT_S = 1800     # log a "spotted" event if state unchanged this long


@dataclass
class Entity:
    entity_id: str
    cls: str
    subtype: str
    label: str
    color: Optional[str] = None
    make_model: Optional[str] = None
    clothing: Optional[str] = None
    first_seen: str = ""
    last_seen: str = ""
    sightings: int = 0
    zone: Optional[str] = None
    zone_since: Optional[str] = None
    last_action: Optional[str] = None
    last_state: Optional[tuple] = None
    last_event_ts: Optional[str] = None
    visits: List[dict] = field(default_factory=list)   # [{"enter": ts, "exit": ts|None}]
    known: bool = False
    owner: Optional[str] = None
    flagged: bool = False
    track_key: Optional[str] = None
    expected_note: Optional[str] = None

    @property
    def open_visit(self) -> Optional[dict]:
        if self.visits and self.visits[-1]["exit"] is None:
            return self.visits[-1]
        return None

    def dwell_s(self, now_ts: str) -> int:
        return to_sec(now_ts) - to_sec(self.zone_since) if self.zone_since else 0

    def visit_times(self) -> str:
        return ", ".join(hhmm(v["enter"]) for v in self.visits)


def make_label(det: Detection) -> str:
    if det.cls == "person":
        cl = det.attrs.get("clothing")
        return f"Person in {cl}" if cl else "Person"
    parts = [det.color] if det.color else []
    parts.append(det.make_model if det.make_model else ("SUV" if det.subtype == "suv" else det.subtype))
    label = " ".join(parts)
    return label[0].upper() + label[1:]


class EntityMemory:
    def __init__(self, site: dict):
        self.entities: Dict[str, Entity] = {}
        self.known_vehicles = site.get("known_vehicles", [])
        self.expected = site.get("expected", [])
        self._counter = {"vehicle": 0, "person": 0}

    # ---------- matching ----------
    def _match(self, det: Detection) -> Optional[Entity]:
        cands = [e for e in self.entities.values() if e.cls == det.cls]
        tk = det.attrs.get("track_id")
        if tk:  # video mode: the tracker already gives a stable identity
            return next((e for e in cands if e.track_key == tk), None)
        if det.cls == "vehicle":
            for e in cands:
                same_type = e.subtype == det.subtype or (det.make_model and e.make_model == det.make_model)
                if same_type and e.color == det.color and (
                        det.make_model is None or e.make_model in (None, det.make_model)):
                    return e
            return None
        clothing = det.attrs.get("clothing")
        if clothing:  # appearance re-ID (low confidence in real life; fine for sim)
            for e in cands:
                if e.clothing == clothing:
                    return e
            return None
        for e in cands:  # no appearance cue: temporal continuity in same zone
            if (e.clothing is None and e.zone == det.zone
                    and det.sec - to_sec(e.last_seen) <= CONTINUITY_GAP_S):
                return e
        return None

    def _create(self, det: Detection) -> Entity:
        self._counter[det.cls] += 1
        prefix = "V" if det.cls == "vehicle" else "P"
        e = Entity(entity_id=f"{prefix}{self._counter[det.cls]:03d}", cls=det.cls,
                   subtype=det.subtype, label=make_label(det), color=det.color,
                   make_model=det.make_model, clothing=det.attrs.get("clothing"),
                   track_key=det.attrs.get("track_id"))
        for kv in self.known_vehicles:
            if (det.cls == "vehicle" and kv.get("color") == det.color
                    and kv.get("make_model") == det.make_model):
                e.known, e.owner = True, kv.get("owner")
        self.entities[e.entity_id] = e
        return e

    def _expected(self, det: Detection) -> Optional[str]:
        """Note of a scheduled activity this sighting matches (e.g. the daily delivery), else None."""
        vals = {"cls": det.cls, "subtype": det.subtype, "color": det.color,
                "make_model": det.make_model, "clothing": det.attrs.get("clothing")}
        for ex in self.expected:
            keys = [k for k in vals if k in ex]
            if keys and all(ex[k] == vals[k] for k in keys) and in_window(det.sec, *ex["window"]):
                return ex["note"]
        return None

    # ---------- update ----------
    def observe(self, det: Detection) -> tuple[Entity, dict]:
        """Attach det to an entity, update its context, return change flags."""
        e = self._match(det)
        is_new = e is None
        if is_new:
            e = self._create(det)
        det.entity_id = e.entity_id
        gap = None if is_new else det.sec - to_sec(e.last_seen)

        # dwell in zone
        if is_new or e.zone != det.zone or gap > CONTINUITY_GAP_S:
            e.zone, e.zone_since = det.zone, det.ts

        # visits
        new_visit = False
        if det.cls == "vehicle":
            # A parked vehicle persists between patrols, so a vehicle visit only
            # ends on an explicit exit (or a fresh entry that implies a missed exit).
            if det.action == "entering" and e.open_visit and gap > CONTINUITY_GAP_S:
                e.open_visit["exit"] = e.last_seen
            start = e.open_visit is None and (
                is_new or det.action == "entering"
                or (gap > VISIT_GAP_S and det.action != "exiting"))
        else:
            # People have no reliable exit cue: a long gap means a new visit.
            if e.open_visit and gap is not None and gap > VISIT_GAP_S:
                e.open_visit["exit"] = e.last_seen
            start = e.open_visit is None
        if start:
            e.visits.append({"enter": det.ts, "exit": None})
            new_visit = True
        if det.action == "exiting" and e.open_visit:
            e.open_visit["exit"] = det.ts

        # state change -> event?
        state = (det.zone, det.action)
        state_changed = state != e.last_state
        resight = (not state_changed and e.last_event_ts is not None
                   and det.sec - to_sec(e.last_event_ts) >= RESIGHT_EVENT_S)

        e.last_state, e.last_action = state, det.action
        e.last_seen = det.ts
        e.expected_note = self._expected(det)
        e.first_seen = e.first_seen or det.ts
        e.sightings += 1
        if state_changed or resight:
            e.last_event_ts = det.ts

        return e, {"is_new": is_new, "new_visit": new_visit,
                   "state_changed": state_changed, "resight": resight}
