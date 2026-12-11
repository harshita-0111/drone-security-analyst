"""Video-mode logic tests with fake tracker output (no YOLO / GPU needed)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.pipeline import DroneSecurityAgent  # noqa: E402
from agent.video import Obs, build_frames, color_name  # noqa: E402

CFG = {"name": "t", "start_ts": "18:20:00", "time_scale": 10, "zone": "parking"}


def still(tid, cls, x, y, secs, color="white", size=60):
    return [Obs(t, tid, cls, (x, y, x + size, y + size), color) for t in secs]


def moving(tid, cls, secs, color="red", speed=40, size=60):
    return [Obs(t, tid, cls, (i * speed, 100, i * speed + size, 100 + size), color)
            for i, t in enumerate(secs)]


def test_color_name():
    assert color_name(30, 30, 200) == "red"
    assert color_name(240, 240, 240) == "white"
    assert color_name(200, 60, 30) == "blue"


def test_parked_cars_are_counted_not_logged():
    obs = still(1, "car", 10, 10, range(10)) + still(2, "car", 200, 10, range(10), "black")
    frames = build_frames(obs, CFG, duration=9)
    assert "occupancy 2 parked vehicles" in frames[5].caption
    agent = DroneSecurityAgent()
    agent.run(frames)
    assert agent.index.stats()["entities"] == 0


def test_moving_vehicle_gets_one_entity_per_track():
    obs = moving(7, "car", range(10)) + moving(8, "car", range(10))   # same colour, two tracks
    agent = DroneSecurityAgent()
    agent.run(build_frames(obs, CFG, duration=9))
    assert len([e for e in agent.index.entities() if e["cls"] == "vehicle"]) == 2


def test_flicker_tracks_ignored():
    obs = still(1, "person", 5, 5, [0, 1])          # only 2 observations
    frames = build_frames(obs, CFG, duration=5)
    assert all("person in" not in f.caption for f in frames)


def test_time_lapse_clock():
    frames = build_frames(still(1, "car", 1, 1, range(5)), CFG, duration=4)
    assert [f.ts for f in frames][:3] == ["18:20:00", "18:20:10", "18:20:20"]


def test_emergency_keyword_raises_alert():
    cfg = dict(CFG, keyframe_captions={"2": "police suv with flashing lights"})
    agent = DroneSecurityAgent()
    agent.run(build_frames(still(1, "car", 1, 1, range(6)), cfg, duration=5))
    a = [x for x in agent.index.alerts() if x["rule_id"] == "E1_emergency_vehicles"]
    assert len(a) == 1 and a[0]["category"] == "safety"


def test_person_night_loitering_from_video_tracks():
    cfg = dict(CFG, start_ts="23:30:00", time_scale=20)
    obs = still(3, "person", 50, 50, range(12), "blue")
    agent = DroneSecurityAgent()
    agent.run(build_frames(obs, cfg, duration=11))
    assert any(a["rule_id"] == "R1_night_loitering" for a in agent.index.alerts())


def test_camera_pan_does_not_make_parked_cars_drive():
    # 6 parked cars all shifting 50 px/s because the drone pans; one real mover on top
    obs = []
    for k in range(6):
        obs += [Obs(t, k, "car", (k * 100 + t * 50, 10, k * 100 + t * 50 + 60, 70), "white")
                for t in range(8)]
    obs += [Obs(t, 99, "car", (t * 50 + t * 120, 300, t * 50 + t * 120 + 60, 360), "red")
            for t in range(8)]
    frames = build_frames(obs, CFG, duration=7)
    cap = frames[6].caption
    assert cap.count("driving") == 1 and "red car driving" in cap
    assert "occupancy 6 parked vehicles" in cap


def test_per_clip_thresholds_filter_short_tracks():
    obs = moving(5, "car", range(5))              # 5 observations
    assert "driving" in build_frames(obs, CFG, duration=4)[4].caption
    strict = dict(CFG, min_track_obs=8)
    assert all("driving" not in f.caption for f in build_frames(obs, strict, duration=4))
