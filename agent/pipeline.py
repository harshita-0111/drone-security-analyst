"""DroneSecurityAgent: frame in -> detections, events, alerts out (and indexed)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List

from .index import FrameIndex
from .memory import EntityMemory
from .models import Alert, Detection, Event, Frame, hhmm
from .perception import parse_caption
from .risk import score
from .rules import RuleEngine

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RULES = ROOT / "config" / "rules.json"
DEFAULT_SITE = ROOT / "config" / "site.json"

ACTION_PHRASE = {
    "entering": "entered via", "exiting": "exited via", "parked": "parked at",
    "standing": "standing at", "walking": "walking near", "running": "running across",
    "climbing": "climbing", "crouching": "crouching at", "loitering": "loitering at",
    "driving": "driving on", "carrying": "carrying items at",
}


@dataclass
class FrameResult:
    frame: Frame
    detections: List[Detection] = field(default_factory=list)
    events: List[Event] = field(default_factory=list)
    alerts: List[Alert] = field(default_factory=list)


class DroneSecurityAgent:
    def __init__(self, db_path: str = ":memory:", rules_path=DEFAULT_RULES,
                 site_path=DEFAULT_SITE):
        self.site = json.loads(Path(site_path).read_text())
        rules_cfg = json.loads(Path(rules_path).read_text())
        self.zone_names = {k: v["name"] for k, v in self.site["zones"].items()}
        self.index = FrameIndex(db_path)
        self.memory = EntityMemory(self.site)
        self.rules = RuleEngine(rules_cfg, self.site)

    def _event_message(self, label, action, zone, ts, resight):
        phrase = "spotted at" if resight or not action else ACTION_PHRASE.get(action, f"{action} at")
        if action == "exiting" and "gate" not in zone:
            phrase = "leaving"
        return f"{label} {phrase} {self.zone_names.get(zone, zone)}, {hhmm(ts)}."

    def process(self, frame: Frame) -> FrameResult:
        res = FrameResult(frame=frame)
        self.index.add_frame(frame)
        for det in parse_caption(frame):
            ent, ch = self.memory.observe(det)
            self.index.add_detection(det)
            res.detections.append(det)
            if ch["state_changed"] or ch["resight"]:
                ev = Event(ts=det.ts, frame_id=frame.frame_id, entity_id=ent.entity_id,
                           zone=det.zone,
                           event_type=f"{det.cls}_{'sighting' if ch['resight'] else (det.action or 'sighting')}",
                           message=self._event_message(ent.label, det.action, det.zone,
                                                       det.ts, ch["resight"])
                           + (f" Expected: {ent.expected_note} ✓" if ent.expected_note else ""))
                self.index.add_event(ev)
                res.events.append(ev)
            was_flagged = ent.flagged
            for a in self.rules.evaluate(det, ent, ch):
                a.risk, a.factors = score(a, self.site, det, ent, was_flagged)
                self.index.add_alert(a)
                res.alerts.append(a)
            self.index.upsert_entity(ent)
        for a in self.rules.evaluate_telemetry(frame):
            a.risk, a.factors = score(a, self.site)
            self.index.add_alert(a)
            res.alerts.append(a)
        self.index.commit()
        return res

    def run(self, frames: Iterable[Frame], verbose: bool = False) -> List[FrameResult]:
        out = []
        for f in frames:
            r = self.process(f)
            out.append(r)
            if verbose:
                for ev in r.events:
                    print(f"  LOG    {ev.message}")
                for a in r.alerts:
                    print(f"  ALERT  [{a.severity}] {a.message}  ->  {a.recommendation}")
        return out
