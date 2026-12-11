"""Behaviour tests for the drone security agent (run: pytest -q)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.models import Frame, Telemetry  # noqa: E402
from agent.perception import parse_caption  # noqa: E402
from agent.pipeline import DroneSecurityAgent  # noqa: E402
from agent.simulator import generate_day, generate_random_day  # noqa: E402


def mk(fid, ts, caption, zone="main_gate", battery=90.0):
    return Frame(fid, ts, caption, Telemetry(ts, zone, 0.0, 0.0, 40.0, 0.0, battery))


@pytest.fixture(scope="module")
def day():
    agent = DroneSecurityAgent()
    agent.run(generate_day())
    return agent


def alerts_by_rule(agent, rule_id):
    return [a for a in agent.index.alerts() if a["rule_id"] == rule_id]


# ---------------- perception ----------------
def test_parser_vehicle_attributes():
    d = parse_caption(mk(1, "09:14:00", "blue Ford F150 pickup truck entering through main gate"))
    assert len(d) == 1
    assert (d[0].cls, d[0].subtype, d[0].color, d[0].make_model, d[0].action) == \
        ("vehicle", "truck", "blue", "Ford F150", "entering")


def test_parser_subject_is_earliest_mention():
    d = parse_caption(mk(1, "09:15:00", "man in grey shirt walking from truck to office"))
    assert len(d) == 1 and d[0].cls == "person" and d[0].attrs["clothing"] == "grey shirt"


def test_parser_multi_object_and_negation():
    d = parse_caption(mk(1, "10:00:00", "red car parked; person in blue shirt walking; no activity"))
    assert [x.cls for x in d] == ["vehicle", "person"]
    assert parse_caption(mk(2, "10:00:30", "parking lot quiet; no people or moving vehicles")) == []


# ---------------- logging ----------------
def test_truck_logged_correctly(day):
    msgs = [e["message"] for e in day.index.events()]
    assert "Blue Ford F150 spotted at garage, 12:00." in msgs
    assert "Blue Ford F150 entered via main gate, 09:14." in msgs


def test_parked_vehicle_is_one_visit_not_two(day):
    f150 = next(e for e in day.index.entities() if e["label"] == "Blue Ford F150")
    assert [v["enter"][:5] for v in f150["visits"]] == ["09:14", "23:40"]


# ---------------- alerts ----------------
def test_alert_raised_at_midnight_for_loitering(day):
    a = alerts_by_rule(day, "R1_night_loitering")[0]
    assert a["zone"] == "main_gate" and a["severity"] == "HIGH"
    assert "since 00:01" in a["message"] and a["ts"] <= "00:03:30"


def test_loitering_alert_not_spammed(day):
    early = [a for a in alerts_by_rule(day, "R1_night_loitering") if a["ts"] < "01:00:00"]
    assert len(early) == 1


def test_perimeter_breach_is_critical(day):
    a = alerts_by_rule(day, "R2_perimeter_breach")
    assert len(a) == 1 and a[0]["severity"] == "CRITICAL" and a[0]["ts"].startswith("02:29")


def test_repeat_unknown_vehicle_at_night(day):
    rep = alerts_by_rule(day, "R5_repeat_visitor")
    assert len(rep) == 1 and "09:14, 23:40" in rep[0]["message"]
    night = alerts_by_rule(day, "R4_after_hours_vehicle")
    assert len(night) == 1 and night[0]["severity"] == "HIGH"


def test_known_resident_vehicle_never_alerts(day):
    swift = next(e for e in day.index.entities() if e["label"] == "White Maruti Swift")
    assert swift["known"] == 1
    assert not [a for a in day.index.alerts() if a["entity_id"] == swift["entity_id"]]


def test_daytime_delivery_raises_no_security_alert(day):
    assert not [a for a in day.index.alerts() if "14:00:00" <= a["ts"] <= "14:15:00"]


def test_flagged_person_reappearance_links_incidents(day):
    a = alerts_by_rule(day, "R6_flagged_reappearance")
    assert len(a) == 1 and "00:01" in a[0]["message"] and a[0]["ts"].startswith("23:41")


def test_low_battery_safety_alert(day):
    a = day.index.alerts(category="safety")
    assert len(a) == 1 and a[0]["rule_id"] == "S1_low_battery"


# ---------------- indexing / queries ----------------
def test_query_by_object(day):
    ev = day.index.events_for_object("trucks")
    assert ev and all("F150" in e["message"] for e in ev)
    assert len(day.index.frames_with_object("person")) >= 10


def test_query_by_time(day):
    frames = day.index.frames_between("00:00", "00:06")
    assert len(frames) == 11 and frames[0]["ts"] == "00:00:30"


def test_full_text_search(day):
    hits = day.index.search("hoodie")
    assert {h["ts"][:2] for h in hits} == {"00", "23"}


# ---------------- emergency / dynamic inputs ----------------
def test_breach_alerts_even_in_daytime():
    agent = DroneSecurityAgent()
    agent.run([mk(1, "12:00:00", "person in red jacket climbing perimeter fence",
                  zone="perimeter_fence")])
    assert agent.index.alerts()[0]["severity"] == "CRITICAL"


@pytest.mark.parametrize("seed", range(10))
def test_random_days_are_consistent(seed):
    agent = DroneSecurityAgent()
    agent.run(generate_random_day(seed))
    idx = agent.index
    climbs = idx._rows("SELECT * FROM detections WHERE action='climbing' AND zone='perimeter_fence'")
    breaches = alerts_by_rule(agent, "R2_perimeter_breach")
    assert bool(climbs) == bool(breaches)
    for d in idx._rows("SELECT * FROM detections"):
        assert d["entity_id"] is not None
