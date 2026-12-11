import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.incidents import build_incidents  # noqa: E402
from agent.pipeline import DroneSecurityAgent  # noqa: E402
from agent.simulator import generate_day  # noqa: E402


@pytest.fixture(scope="module")
def ix():
    a = DroneSecurityAgent()
    a.run(generate_day())
    return a.index


def test_alerts_grouped_into_fewer_incidents(ix):
    incs = build_incidents(ix)
    assert len(ix.alerts()) == 8 and len(incs) == 3


def test_breach_incident_tells_one_story(ix):
    inc = next(i for i in build_incidents(ix) if i["severity"] == "CRITICAL")
    assert inc["start"].startswith("02:29") and inc["end"].startswith("02:32")
    assert {a["rule_id"] for a in inc["alerts"]} == {"R2_perimeter_breach", "R3_restricted_zone_night", "S1_low_battery"}
    texts = " ".join(t["text"] for t in inc["timeline"])
    assert "climbing perimeter fence" in texts and "running across backyard" in texts
    assert any("Dispatch guard" in a for a in inc["actions"])


def test_night_return_linked_to_midnight_incident(ix):
    last = build_incidents(ix)[-1]
    assert set(last["who"]) == {"Blue Ford F150", "Person in dark hoodie"} and last["linked"] == [1]


def test_risk_explains_itself(ix):
    breach = next(a for a in ix.alerts() if a["rule_id"] == "R2_perimeter_breach")
    reasons = [f[0] for f in breach["factors"]]
    assert "night time" in reasons and "behaviour: climbing" in reasons
    assert any("perimeter fence" in r for r in reasons)
    loiter = next(a for a in ix.alerts() if a["rule_id"] == "R1_night_loitering")
    assert loiter["risk"] < breach["risk"]


def test_battery_alert_has_no_zone_sensitivity(ix):
    bat = next(a for a in ix.alerts() if a["rule_id"] == "S1_low_battery")
    assert not any("sensitive zone" in f[0] for f in bat["factors"])


def test_expected_delivery_marked(ix):
    msgs = [e["message"] for e in ix.events() if "Tata Ace" in e["message"]]
    assert msgs and all("Expected: daily supplier delivery" in m for m in msgs)


def test_same_van_at_night_is_not_expected():
    from agent.models import Frame, Telemetry
    a = DroneSecurityAgent()
    a.run([Frame(1, "02:00:00", "yellow Tata Ace van entering through main gate",
                 Telemetry("02:00:00", "main_gate", 0, 0, 40, 0, 80))])
    ev = a.index.events()[0]["message"]
    al = a.index.alerts()
    assert "Expected" not in ev and al and al[0]["rule_id"] == "R4_after_hours_vehicle"
