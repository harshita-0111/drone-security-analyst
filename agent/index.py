"""Frame-by-frame index in SQLite (+ FTS5 full-text search on captions).

Tables: frames, detections, entities, events, alerts.
Queryable by time range, by object ("truck", "person", "blue"), by entity,
and by free text over captions.
"""
from __future__ import annotations

import json
import sqlite3
from typing import List, Optional

from .memory import Entity
from .models import SEVERITY_ORDER, Alert, Detection, Event, Frame, to_sec

SCHEMA = """
CREATE TABLE IF NOT EXISTS frames (
  frame_id INTEGER PRIMARY KEY, ts TEXT, ts_sec INTEGER, caption TEXT, zone TEXT,
  lat REAL, lon REAL, alt_m REAL, heading_deg REAL, battery_pct REAL, source TEXT);
CREATE TABLE IF NOT EXISTS detections (
  id INTEGER PRIMARY KEY AUTOINCREMENT, frame_id INTEGER, ts TEXT, ts_sec INTEGER,
  zone TEXT, cls TEXT, subtype TEXT, color TEXT, make_model TEXT, action TEXT,
  entity_id TEXT, attrs TEXT, confidence REAL);
CREATE TABLE IF NOT EXISTS entities (
  entity_id TEXT PRIMARY KEY, cls TEXT, subtype TEXT, label TEXT, color TEXT,
  make_model TEXT, first_seen TEXT, last_seen TEXT, sightings INTEGER,
  visits TEXT, known INTEGER, owner TEXT, flagged INTEGER, track_key TEXT, expected TEXT);
CREATE TABLE IF NOT EXISTS events (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, ts_sec INTEGER, frame_id INTEGER,
  entity_id TEXT, zone TEXT, event_type TEXT, message TEXT);
CREATE TABLE IF NOT EXISTS alerts (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, ts_sec INTEGER, frame_id INTEGER,
  rule_id TEXT, severity TEXT, category TEXT, entity_id TEXT, zone TEXT,
  message TEXT, recommendation TEXT, risk INTEGER, factors TEXT, snapshot TEXT);
CREATE INDEX IF NOT EXISTS idx_frames_ts ON frames(ts_sec);
CREATE INDEX IF NOT EXISTS idx_det_obj ON detections(subtype, color, cls);
CREATE INDEX IF NOT EXISTS idx_det_ent ON detections(entity_id);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(ts_sec);
"""

SYNONYMS = {"people": "person", "persons": "person", "humans": "person", "human": "person",
            "vehicles": "vehicle", "trucks": "truck", "cars": "car", "vans": "van",
            "pickup": "truck", "lorry": "truck", "bikes": "motorcycle", "bike": "motorcycle"}


def _norm(term: str) -> str:
    t = term.strip().lower()
    return SYNONYMS.get(t, t)


class FrameIndex:
    def __init__(self, path: str = ":memory:"):
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        try:
            self.conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts "
                              "USING fts5(caption, frame_id UNINDEXED)")
            self.fts = True
        except sqlite3.OperationalError:
            self.fts = False

    # ---------- writes ----------
    def add_frame(self, f: Frame):
        t = f.telemetry
        self.conn.execute(
            "INSERT OR REPLACE INTO frames VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (f.frame_id, f.ts, f.sec, f.caption, t.zone, t.lat, t.lon, t.alt_m,
             t.heading_deg, t.battery_pct, f.source))
        if self.fts:
            self.conn.execute("INSERT INTO frames_fts(caption, frame_id) VALUES (?,?)",
                              (f.caption, f.frame_id))

    def add_detection(self, d: Detection):
        self.conn.execute(
            "INSERT INTO detections (frame_id, ts, ts_sec, zone, cls, subtype, color, "
            "make_model, action, entity_id, attrs, confidence) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (d.frame_id, d.ts, d.sec, d.zone, d.cls, d.subtype, d.color, d.make_model,
             d.action, d.entity_id, json.dumps(d.attrs), d.confidence))

    def add_event(self, e: Event):
        self.conn.execute(
            "INSERT INTO events (ts, ts_sec, frame_id, entity_id, zone, event_type, message) "
            "VALUES (?,?,?,?,?,?,?)",
            (e.ts, to_sec(e.ts), e.frame_id, e.entity_id, e.zone, e.event_type, e.message))

    def add_alert(self, a: Alert):
        self.conn.execute(
            "INSERT INTO alerts (ts, ts_sec, frame_id, rule_id, severity, category, entity_id, "
            "zone, message, recommendation, risk, factors) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (a.ts, to_sec(a.ts), a.frame_id, a.rule_id, a.severity, a.category,
             a.entity_id, a.zone, a.message, a.recommendation, a.risk, json.dumps(a.factors)))

    def set_snapshot(self, alert_id: int, path: str):
        self.conn.execute("UPDATE alerts SET snapshot = ? WHERE id = ?", (path, alert_id))
        self.conn.commit()

    def upsert_entity(self, e: Entity):
        self.conn.execute(
            "INSERT OR REPLACE INTO entities VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (e.entity_id, e.cls, e.subtype, e.label, e.color, e.make_model, e.first_seen,
             e.last_seen, e.sightings, json.dumps(e.visits), int(e.known), e.owner,
             int(e.flagged), e.track_key, e.expected_note))

    def commit(self):
        self.conn.commit()

    # ---------- queries ----------
    def _rows(self, sql, params=()) -> List[dict]:
        return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def frames_between(self, start: str, end: str) -> List[dict]:
        return self._rows("SELECT * FROM frames WHERE ts_sec BETWEEN ? AND ? ORDER BY ts_sec",
                          (to_sec(start), to_sec(end)))

    def frames_with_object(self, term: str) -> List[dict]:
        t = _norm(term)
        return self._rows(
            """SELECT DISTINCT f.* FROM frames f JOIN detections d ON d.frame_id = f.frame_id
               WHERE d.cls = ? OR d.subtype = ? OR d.color = ? OR lower(d.make_model) LIKE ?
               ORDER BY f.ts_sec""", (t, t, t, f"%{t}%"))

    def events_for_object(self, term: str) -> List[dict]:
        t = _norm(term)
        return self._rows(
            """SELECT ev.*, en.label, en.subtype FROM events ev
               JOIN entities en ON en.entity_id = ev.entity_id
               WHERE en.cls = ? OR en.subtype = ? OR en.color = ? OR lower(en.label) LIKE ?
               ORDER BY ev.ts_sec""", (t, t, t, f"%{t}%"))

    def search(self, text: str) -> List[dict]:
        if self.fts:
            try:
                return self._rows(
                    """SELECT f.* FROM frames_fts x JOIN frames f ON f.frame_id = x.frame_id
                       WHERE frames_fts MATCH ? ORDER BY f.ts_sec""", (text,))
            except sqlite3.OperationalError:
                pass
        return self._rows("SELECT * FROM frames WHERE caption LIKE ? ORDER BY ts_sec",
                          (f"%{text}%",))

    def alerts(self, min_severity: Optional[str] = None, category: Optional[str] = None):
        rows = self._rows("SELECT * FROM alerts ORDER BY ts_sec, id")
        for r in rows:
            r["factors"] = json.loads(r["factors"]) if r.get("factors") else []
        if min_severity:
            floor = SEVERITY_ORDER[min_severity]
            rows = [r for r in rows if SEVERITY_ORDER.get(r["severity"], 0) >= floor]
        if category:
            rows = [r for r in rows if r["category"] == category]
        return rows

    def events(self) -> List[dict]:
        return self._rows("SELECT * FROM events ORDER BY ts_sec, id")

    def entities(self) -> List[dict]:
        rows = self._rows("SELECT * FROM entities ORDER BY entity_id")
        for r in rows:
            r["visits"] = json.loads(r["visits"])
        return rows

    def entity_timeline(self, entity_id: str) -> List[dict]:
        return self._rows("SELECT * FROM detections WHERE entity_id = ? ORDER BY ts_sec",
                          (entity_id,))

    def stats(self) -> dict:
        q = lambda s: self.conn.execute(s).fetchone()[0]
        return {"frames": q("SELECT COUNT(*) FROM frames"),
                "detections": q("SELECT COUNT(*) FROM detections"),
                "entities": q("SELECT COUNT(*) FROM entities"),
                "events": q("SELECT COUNT(*) FROM events"),
                "alerts": q("SELECT COUNT(*) FROM alerts")}
