"""Deterministic rules engine.

Alerts come from declarative rules (config/rules.json), not from the LLM, so
they are testable and explainable. Each rule has a type; the engine evaluates
every detection (plus per-frame telemetry rules) against them.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

from .memory import Entity
from .models import Alert, Detection, Frame, hhmm, in_window, to_sec

OPS = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b,
       ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}


class _SafeDict(defaultdict):
    def __missing__(self, key):
        return "{" + key + "}"


class RuleEngine:
    def __init__(self, rules_cfg: dict, site: dict):
        self.rules: List[dict] = rules_cfg["rules"]
        self.windows: Dict[str, list] = rules_cfg.get("windows", {})
        self.zone_names = {k: v["name"] for k, v in site["zones"].items()}
        self._last_fired: Dict[tuple, int] = {}

    # ---------- helpers ----------
    def _window_ok(self, rule: dict, sec: int) -> bool:
        w = rule.get("window")
        if not w:
            return True
        start, end = self.windows[w]
        return in_window(sec, start, end)

    def _cooldown_ok(self, rule: dict, key, sec: int) -> bool:
        last = self._last_fired.get((rule["id"], key))
        cd = rule.get("cooldown_s", 600)
        return last is None or sec - last >= cd

    def _fire(self, rule, sec, ctx, frame_id, ts, entity_id=None, zone=None, severity=None):
        self._last_fired[(rule["id"], entity_id)] = sec
        fmt = _SafeDict(str, ctx)
        return Alert(ts=ts, frame_id=frame_id, rule_id=rule["id"],
                     severity=severity or rule["severity"],
                     category=rule.get("category", "security"),
                     message=rule["message"].format_map(fmt),
                     recommendation=rule.get("recommendation", "").format_map(fmt),
                     entity_id=entity_id, zone=zone)

    # ---------- per-detection rules ----------
    def evaluate(self, det: Detection, ent: Entity, changes: dict) -> List[Alert]:
        alerts = []
        sec = det.sec
        dwell = ent.dwell_s(det.ts)
        ctx = {"label": ent.label, "zone": self.zone_names.get(det.zone, det.zone),
               "ts": hhmm(det.ts), "since": hhmm(ent.zone_since or det.ts),
               "dwell_min": f"{dwell / 60:.0f}", "visits": len(ent.visits),
               "visit_times": ent.visit_times(), "action": det.action or "present",
               "owner": ent.owner or "unknown",
               "carrying": det.attrs.get("carrying", "")}

        for r in self.rules:
            t = r["type"]
            if t in ("telemetry", "caption_keyword"):
                continue
            if r.get("cls") and r["cls"] != det.cls:
                continue
            if r.get("zones") and det.zone not in r["zones"]:
                continue
            if not self._window_ok(r, sec):
                continue
            if r.get("ignore_known") and ent.known:
                continue

            hit, severity = False, None
            if t == "dwell":
                hit = dwell >= r["min_dwell_s"]
            elif t == "action_in_zone":
                hit = det.action in r["actions"]
            elif t == "zone_presence":
                hit = True
            elif t == "vehicle_entry":
                hit = det.cls == "vehicle" and det.action == "entering" and changes["new_visit"]
                if hit and not ent.known:
                    severity = r.get("severity_unknown", r["severity"])
            elif t == "repeat_visit":
                hit = changes["new_visit"] and len(ent.visits) >= r["min_visits"]
            elif t == "flagged_reappearance":
                hit = changes["new_visit"] and ent.flagged and len(ent.visits) >= 2

            if hit and self._cooldown_ok(r, ent.entity_id, sec):
                alerts.append(self._fire(r, sec, ctx, det.frame_id, det.ts,
                                         ent.entity_id, det.zone, severity))

        if any(a.category == "security" and a.severity in ("HIGH", "CRITICAL") for a in alerts):
            ent.flagged = True
        return alerts

    # ---------- per-frame telemetry rules ----------
    def evaluate_telemetry(self, frame: Frame) -> List[Alert]:
        alerts = []
        tel = frame.telemetry
        text = frame.caption.lower()
        for r in self.rules:
            if r["type"] == "caption_keyword":
                hit = next((k for k in r["keywords"] if k in text), None)
                if hit and self._cooldown_ok(r, None, frame.sec):
                    ctx = {"ts": hhmm(frame.ts), "keyword": hit,
                           "zone": self.zone_names.get(tel.zone, tel.zone)}
                    alerts.append(self._fire(r, frame.sec, ctx, frame.frame_id, frame.ts,
                                             None, tel.zone))
                continue
            if r["type"] != "telemetry":
                continue
            val = getattr(tel, r["field"])
            if OPS[r["op"]](val, r["value"]) and self._cooldown_ok(r, None, frame.sec):
                ctx = {"value": f"{val:.0f}", "ts": hhmm(frame.ts),
                       "zone": self.zone_names.get(tel.zone, tel.zone)}
                alerts.append(self._fire(r, frame.sec, ctx, frame.frame_id, frame.ts,
                                         None, tel.zone))
        return alerts
