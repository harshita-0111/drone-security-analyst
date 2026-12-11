"""Follow-up Q&A + one-sentence summary.

Two layers: (1) offline intent router that answers from the SQLite index with no
LLM (always works, fully deterministic), (2) optional Gemini answer grounded on a
compact context dump of the index when GEMINI_API_KEY is set.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from typing import List, Optional, Tuple

from .index import FrameIndex
from .models import SEVERITY_ORDER, from_sec, to_sec

OBJECTS = {
    "person": ["person", "people", "man", "men", "woman", "pedestrian", "pedestrians", "human", "humans", "intruder"],
    "truck": ["truck", "trucks", "pickup", "f150", "lorry"],
    "car": ["car", "cars", "sedan", "swift"],
    "van": ["van", "vans", "tempo"],
    "suv": ["suv", "suvs", "jeep"],
    "motorcycle": ["motorcycle", "motorbike", "bike", "bikes", "scooter"],
    "bus": ["bus", "buses"],
    "vehicle": ["vehicle", "vehicles", "gaadi", "gadi"],
}
COLORS = ["blue", "red", "white", "black", "silver", "grey", "gray", "green", "yellow", "orange", "brown", "maroon"]
PERIODS = {"night": ("22:00", "05:00"), "midnight": ("23:30", "01:00"), "morning": ("05:00", "12:00"),
           "afternoon": ("12:00", "17:00"), "evening": ("17:00", "22:00")}
ZONE_WORDS = ["gate", "garage", "warehouse", "parking", "backyard", "fence", "perimeter", "driveway"]

HELP = ("I can answer things like: *What objects were in the video?*, *Show all truck events*, "
        "*Any alerts at night?*, *What happened between 23:30 and 23:59?*, *How many times did the "
        "blue truck visit?*, *Give me a summary.*")


def _find_object(q: str) -> Optional[str]:
    words = set(re.findall(r"[a-z0-9]+", q))
    for obj, syns in OBJECTS.items():
        if words & set(syns):
            return obj
    return None


def _find_color(q: str) -> Optional[str]:
    w = set(re.findall(r"[a-z]+", q))
    c = next((c for c in COLORS if c in w), None)
    return "grey" if c == "gray" else c


def _find_window(q: str) -> Optional[Tuple[int, int, str]]:
    m = re.search(r"(\d{1,2})[:.](\d{2})\s*(?:to|-|–|and|till|until)\s*(\d{1,2})[:.](\d{2})", q)
    if m:
        a, b = int(m[1]) * 3600 + int(m[2]) * 60, int(m[3]) * 3600 + int(m[4]) * 60
        return a, b, f"{from_sec(a)[:5]}–{from_sec(b)[:5]}"
    m = re.search(r"\bat (\d{1,2})[:.](\d{2})\b", q)
    if m:
        a = int(m[1]) * 3600 + int(m[2]) * 60
        return a - 300, a + 300, f"around {from_sec(a)[:5]}"
    for name, (s, e) in PERIODS.items():
        if re.search(rf"\b{name}\b", q):
            return to_sec(s), to_sec(e), name
    return None


def _in_window(sec: int, w) -> bool:
    if not w:
        return True
    a, b = w[0], w[1]
    return a <= sec < b if a < b else (sec >= a or sec < b)


def _fmt_alert(a) -> str:
    return f"- **[{a['severity']}]** {a['ts'][:5]}: {a['message']}  \n  _→ {a['recommendation']}_"


def summarize(ix: FrameIndex) -> str:
    st = ix.stats()
    ents = ix.entities()
    people = sum(1 for e in ents if e["cls"] == "person")
    vehicles = sum(1 for e in ents if e["cls"] == "vehicle")
    al = ix.alerts()
    if not st["frames"]:
        return "No frames have been processed yet."
    sev = {s: sum(1 for a in al if a["severity"] == s) for s in ("CRITICAL", "HIGH")}
    top = max(al, key=lambda a: (SEVERITY_ORDER.get(a["severity"], 0), -a["ts_sec"]), default=None)
    first = ix.conn.execute("SELECT MIN(ts), MAX(ts) FROM frames").fetchone()
    tail = ""
    if top:
        msg = top["message"].rstrip(".")
        tail = f"; the most serious was: {msg}" + ("" if top["ts"][:5] in msg else f" at {top['ts'][:5]}")
    return (f"Between {first[0][:5]} and {first[1][:5]} the agent processed {st['frames']} frames, tracked "
            f"{people} people and {vehicles} vehicles, and raised {len(al)} alerts "
            f"({sev['CRITICAL']} critical, {sev['HIGH']} high){tail}.")


def _objects_answer(ix: FrameIndex) -> str:
    ents = ix.entities()
    if not ents:
        return "No objects detected yet."
    by = {}
    for e in ents:
        by.setdefault(e["label"], []).append(e)
    lines = ["**Objects detected**"]
    for label, es in sorted(by.items(), key=lambda kv: -sum(x["sightings"] for x in kv[1]))[:25]:
        visits = sum(len(x["visits"]) for x in es)
        lines.append(f"- {label} ×{len(es)} (sightings: {sum(x['sightings'] for x in es)}, visits: {visits})")
    return "\n".join(lines)


def answer_offline(ix: FrameIndex, question: str) -> str:
    q = question.lower().strip()
    if not q:
        return HELP
    obj, color, win = _find_object(q), _find_color(q), _find_window(q)

    if re.search(r"summar|overview|what happened (today|overall)|tl;?dr", q):
        return summarize(ix)

    if re.search(r"how many", q):
        ents = ix.entities()
        if obj and obj != "vehicle":
            ents = [e for e in ents if e["subtype"] == obj or e["cls"] == obj]
        elif obj == "vehicle":
            ents = [e for e in ents if e["cls"] == "vehicle"]
        if color:
            ents = [e for e in ents if e["color"] == color]
        if re.search(r"time|visit|came|enter", q) and ents:
            return "\n".join(f"- {e['label']} ({e['entity_id']}): {len(e['visits'])} visit(s) at "
                             f"{', '.join(v['enter'][:5] for v in e['visits'])}" for e in ents)
        if re.search(r"alert", q):
            return f"{len(ix.alerts())} alerts in total."
        return f"{len(ents)} distinct {'matching ' if (obj or color) else ''}objects tracked."

    if re.search(r"what objects|which objects|objects (were|in)|list (of )?objects|what (was|were) (in|there)|detected", q):
        return _objects_answer(ix)

    if re.search(r"alert|warn|danger|critical|suspicious|threat|breach|emergenc|incident|unusual|recommend", q):
        al = ix.alerts()
        if re.search(r"critical", q):
            al = [a for a in al if a["severity"] == "CRITICAL"]
        elif re.search(r"\bhigh\b|serious|urgent", q):
            al = [a for a in al if SEVERITY_ORDER.get(a["severity"], 0) >= 3]
        if win:
            al = [a for a in al if _in_window(a["ts_sec"], win)]
        if obj:
            al = [a for a in al if obj in a["message"].lower() or (obj == "person" and "person" in a["message"].lower())]
        if not al:
            return "No matching alerts" + (f" for {win[2]}." if win else ".")
        head = f"**{len(al)} alert(s)**" + (f" ({win[2]})" if win else "")
        return head + "\n" + "\n".join(_fmt_alert(a) for a in al)

    if obj or color:
        ev = ix.events_for_object(obj or color)
        if obj and color:
            ev = [e for e in ev if color in e["label"].lower()]
        if win:
            ev = [e for e in ev if _in_window(e["ts_sec"], win)]
        if not ev:
            return f"No events found for {color or ''} {obj or ''}".strip() + "."
        return (f"**{len(ev)} event(s) for {(color + ' ') if color else ''}{obj or ''}**"
                + (f" ({win[2]})" if win else "") + "\n" + "\n".join(f"- {e['ts'][:5]}: {e['message']}" for e in ev[:40]))

    if win:
        fr = [f for f in ix._rows("SELECT * FROM frames ORDER BY ts_sec") if _in_window(f["ts_sec"], win)]
        if not fr:
            return f"No frames in {win[2]}."
        return (f"**{len(fr)} frame(s), {win[2]}**\n"
                + "\n".join(f"- {f['ts'][:8]} [{f['zone']}] {f['caption'][:140]}" for f in fr[:30]))

    keys = [w for w in re.findall(r"[a-z0-9]+", q) if len(w) > 3 and w not in
            {"what", "show", "when", "where", "which", "there", "were", "this", "that", "video", "frames", "about"}]
    for k in keys:
        hits = ix.search(k)
        if hits:
            return (f"**{len(hits)} frame(s) mention '{k}'**\n"
                    + "\n".join(f"- {h['ts'][:8]} {h['caption'][:140]}" for h in hits[:20]))
    return HELP


# --------------------------------------------------------------------- LLM layer
def build_context(ix: FrameIndex, max_events: int = 80) -> str:
    ents = ix.entities()
    lines = ["STATS: " + json.dumps(ix.stats()), "ENTITIES:"]
    for e in ents[:60]:
        lines.append(f"- {e['entity_id']} {e['label']} visits={[v['enter'][:5] for v in e['visits']]} "
                     f"known={bool(e['known'])} flagged={bool(e['flagged'])}")
    lines.append("ALERTS:")
    for a in ix.alerts():
        lines.append(f"- {a['ts'][:5]} [{a['severity']}] {a['message']} -> {a['recommendation']}")
    lines.append("EVENTS:")
    for e in ix.events()[:max_events]:
        lines.append(f"- {e['ts'][:5]} {e['message']}")
    return "\n".join(lines)


def answer_llm(ix: FrameIndex, question: str) -> Optional[str]:
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        return None
    model = os.environ.get("GEMINI_MODEL", "gemini-2.0-flash")
    prompt = ("You are a drone security analyst. Answer ONLY from the context below; if the answer is "
              "not there say so. Be concise and mention times.\n\n" + build_context(ix) +
              f"\n\nQUESTION: {question}")
    body = {"contents": [{"parts": [{"text": prompt}]}]}
    req = urllib.request.Request(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.load(r)["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception:
        return None


def answer(ix: FrameIndex, question: str, use_llm: bool = True) -> Tuple[str, str]:
    """Returns (answer_markdown, engine) where engine is 'llm' or 'rules'."""
    if use_llm:
        out = answer_llm(ix, question)
        if out:
            return out, "llm"
    return answer_offline(ix, question), "rules"
