import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.pipeline import DroneSecurityAgent  # noqa: E402
from agent.qa import answer, answer_offline, summarize  # noqa: E402
from agent.simulator import generate_day  # noqa: E402


@pytest.fixture(scope="module")
def ix():
    a = DroneSecurityAgent()
    a.run(generate_day())
    return a.index


def test_objects_question(ix):
    out = answer_offline(ix, "What objects were in the video?")
    assert "Blue Ford F150" in out and "Person in dark hoodie" in out


def test_truck_events_question(ix):
    assert answer_offline(ix, "show all truck events").startswith("**9 event(s) for truck**")


def test_time_window_question(ix):
    out = answer_offline(ix, "what happened between 23:30 and 23:59")
    assert "6 frame(s)" in out and "23:40" in out


def test_visits_question(ix):
    assert "09:14, 23:40" in answer_offline(ix, "how many times did the blue truck visit?")


def test_critical_alerts_question(ix):
    out = answer_offline(ix, "critical alerts")
    assert "1 alert" in out and "Perimeter breach" in out


def test_summary_is_one_sentence_no_duplicate_time(ix):
    s = summarize(ix)
    assert s.count(".") == 1 or s.endswith(".")
    assert "02:29 at 02:29" not in s


def test_answer_falls_back_to_rules_without_key(ix, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    txt, eng = answer(ix, "give me a summary")
    assert eng == "rules" and "frames" in txt
