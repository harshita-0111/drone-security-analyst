"""Context-aware risk score (0-100) with a human-readable breakdown of *why*.

Severity stays rule-defined (predictable, tested); risk ranks alerts within a severity and
explains them: zone sensitivity, time of day, behaviour, dwell, history, known/expected.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from .models import Alert, Detection, in_window, to_sec

BASE = {"CRITICAL": 45, "HIGH": 30, "MEDIUM": 20, "LOW": 10, "INFO": 5}
BEHAVIOUR = {"climbing": 25, "running": 10, "crouching": 10, "loitering": 10, "carrying": 5}


def score(alert: Alert, site: dict, det: Optional[Detection] = None, ent=None,
          was_flagged: bool = False) -> Tuple[int, List[Tuple[str, int]]]:
    f: List[Tuple[str, int]] = [(f"{alert.severity.lower()} rule ({alert.rule_id.split('_', 1)[-1].replace('_', ' ')})",
                                 BASE.get(alert.severity, 10))]
    z = site["zones"].get(alert.zone or "", {})
    if z.get("sensitivity") and alert.category == "security":
        f.append((f"{z['name']} is a sensitive zone", z["sensitivity"]))
    sec = to_sec(alert.ts)
    if in_window(sec, *site.get("night", ["22:00", "05:00"])):
        f.append(("night time", 20))
    elif not in_window(sec, *site.get("business_hours", ["00:00", "23:59"])):
        f.append(("outside business hours", 10))
    if det is not None:
        if det.action in BEHAVIOUR:
            f.append((f"behaviour: {det.action}", BEHAVIOUR[det.action]))
        if det.attrs.get("carrying") and det.action != "carrying":
            f.append((f"carrying a {det.attrs['carrying']}", 5))
        if det.attrs.get("headlights_off"):
            f.append(("headlights off", 10))
    if ent is not None:
        dwell = ent.dwell_s(alert.ts)
        if dwell >= 60:
            f.append((f"stayed {dwell // 60} min in one place", min(15, 5 * (dwell // 60))))
        if was_flagged:
            f.append(("already flagged earlier today", 20))
        if len(ent.visits) >= 2:
            f.append((f"visit #{len(ent.visits)} today", 10))
        if ent.known:
            f.append((f"known vehicle ({ent.owner})", -40))
        if ent.expected_note:
            f.append((f"expected: {ent.expected_note}", -30))
    total = max(0, min(100, sum(p for _, p in f)))
    return total, f
