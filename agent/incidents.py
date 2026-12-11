"""Group raw alerts into incidents: one card per real-world situation, with a timeline.

An alert joins an open incident if it involves an object already in that incident (within
15 min) or happens within 3 min of it (co-occurring activity, drone safety alerts).
"""
from __future__ import annotations

from typing import Dict, List

from .index import FrameIndex
from .models import SEVERITY_ORDER

SAME_OBJECT_GAP_S = 900
NEARBY_GAP_S = 180


def build_incidents(ix: FrameIndex, alerts: List[dict] | None = None) -> List[dict]:
    alerts = alerts if alerts is not None else ix.alerts()
    ents: Dict[str, dict] = {e["entity_id"]: e for e in ix.entities()}
    incs: List[dict] = []
    for a in sorted(alerts, key=lambda a: (a["ts_sec"], a["id"])):
        target = None
        for inc in reversed(incs):
            gap = a["ts_sec"] - inc["end_sec"]
            if a["entity_id"] and a["entity_id"] in inc["entities"] and gap <= SAME_OBJECT_GAP_S:
                target = inc
                break
            if gap <= NEARBY_GAP_S:
                target = inc
                break
        if target is None:
            target = {"id": len(incs) + 1, "start_sec": a["ts_sec"], "start": a["ts"], "alerts": [],
                      "entities": [], "zones": []}
            incs.append(target)
        target["alerts"].append(a)
        target["end_sec"], target["end"] = a["ts_sec"], a["ts"]
        if a["entity_id"] and a["entity_id"] not in target["entities"]:
            target["entities"].append(a["entity_id"])
        if a["zone"] and a["zone"] not in target["zones"]:
            target["zones"].append(a["zone"])

    events = ix.events()
    seen_entities: Dict[str, int] = {}
    for inc in incs:
        al = inc["alerts"]
        lead = max(al, key=lambda a: (SEVERITY_ORDER.get(a["severity"], 0), a["risk"] or 0))
        inc["severity"] = lead["severity"]
        inc["risk"] = max(a["risk"] or 0 for a in al)
        inc["lead"] = lead
        inc["title"] = lead["message"]
        inc["categories"] = sorted({a["category"] for a in al})
        labels = [ents[e]["label"] for e in inc["entities"] if e in ents]
        inc["who"] = [l if labels.count(l) == 1 else f"{l} ×{labels.count(l)}"
                      for l in dict.fromkeys(labels)]
        recs = []
        for a in sorted(al, key=lambda a: -(a["risk"] or 0)):
            if a["recommendation"] and a["recommendation"] not in recs:
                recs.append(a["recommendation"])
        inc["actions"] = recs
        inc["snapshot"] = next((a["snapshot"] for a in [lead] + al if a.get("snapshot")), None)
        frame = ix._rows("SELECT caption FROM frames WHERE frame_id = ?", (lead["frame_id"],))
        inc["evidence_caption"] = frame[0]["caption"] if frame else ""
        lo, hi = inc["start_sec"] - 180, inc["end_sec"] + 60
        tl = [{"ts": e["ts"], "sec": e["ts_sec"], "kind": "event", "text": e["message"]}
              for e in events if e["entity_id"] in inc["entities"] and lo <= e["ts_sec"] <= hi]
        tl += [{"ts": a["ts"], "sec": a["ts_sec"], "kind": "alert", "severity": a["severity"],
                "text": a["message"]} for a in al]
        inc["timeline"] = sorted(tl, key=lambda x: (x["sec"], x["kind"] == "alert"))
        inc["linked"] = sorted({seen_entities[e] for e in inc["entities"] if e in seen_entities})
        for e in inc["entities"]:
            seen_entities.setdefault(e, inc["id"])
    return incs
