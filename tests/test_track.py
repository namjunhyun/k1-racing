import json

import numpy as np
import pytest

from conftest import oval
from k1_race.track import LapCounter, Track, TrackError, build_centerline


def test_projection_round_trip(track):
    for s in np.linspace(0, track.length, 40, endpoint=False):
        for d in (-1.0, 0.0, 1.0):
            s2, d2 = track.project(track.to_xy(s, d))
            assert abs(track.delta(s2, s)) < 0.05
            assert abs(d2 - d) < 0.01


def test_left_is_positive(track):
    left = track.to_xy(0) + 0.5 * np.array([-np.sin(track.heading(0)), np.cos(track.heading(0))])
    assert track.project(left)[1] == pytest.approx(0.5, abs=0.01)


def sector_at(track, s, v):
    return {**track.speed_sectors[0], "start_xy": track.to_xy(s).tolist(), "v_max": v}


def test_sector_wraps_past_start(track):
    d = track.to_dict()
    d["speed_sectors"] = [sector_at(track, 10, 0.4), sector_at(track, 40, 1.0)]
    t = Track.from_dict(d, 1.5)
    assert [t.speed_sector(s)["v_max"] for s in (5, 20, 50)] == [1.0, 0.4, 1.0]


def test_sector_stays_put_when_line_is_rebuilt(track):
    d = track.to_dict()
    d["speed_sectors"] = [sector_at(track, 10, 0.4), sector_at(track, 40, 1.0)]
    t = Track.from_dict(d, 1.5)
    shifted = build_centerline(np.roll(oval(), 60, axis=0))  # 출발선이 바뀐 새 기록
    t2, dropped = t.with_centerline(shifted)
    assert not dropped
    for xy in (track.to_xy(20), track.to_xy(50)):
        assert t.speed_sector(t.project(xy)[0])["v_max"] == t2.speed_sector(t2.project(xy)[0])["v_max"]


def test_far_sector_is_dropped_and_reported(track):
    t2, dropped = track.with_centerline(build_centerline(oval(20, 12)))
    assert len(dropped) == 2 and t2.speed_sectors[0]["v_max"] == 0.5


@pytest.mark.parametrize("change", [
    {"version": 2}, {"width_left": float("nan")}, {"centerline": [[0, 0]]}, {"centerline": "x"},
    {"centerline": [[0, 0], [9, 0], [9, float("inf")], [0, 9]]}, {"speed_sectors": []}, {"origin": None},
])
def test_bad_file_is_rejected(track, change):
    with pytest.raises(TrackError):
        Track.from_dict({**track.to_dict(), **change}, 1.5)


@pytest.mark.parametrize("key,value", [
    ("v_max", 1.6), ("v_max", -0.1), ("v_max", True), ("v_max", "1"), ("lookahead", 0.4), ("lookahead", 5.1),
    ("clearance", 0.29), ("d_offset", 2.1), ("start_xy", [0, 0]), ("start_xy", None),
])
def test_bad_sector_is_rejected(track, key, value):
    d = track.to_dict()
    d["speed_sectors"][0][key] = value
    with pytest.raises(TrackError):
        Track.from_dict(d, 1.5)


def test_save_keeps_backup_and_round_trips(track, tmp_path):
    p = tmp_path / "track.json"
    track.save(p)
    track.save(p)
    assert len(list((tmp_path / "backups").glob("*.json"))) == 1
    assert Track.load(p, 1.5).to_dict() == track.to_dict()


def test_nan_token_in_file_is_rejected(track, tmp_path):
    p = tmp_path / "track.json"
    p.write_text(json.dumps({**track.to_dict(), "width_left": float("nan")}))
    with pytest.raises(TrackError):
        Track.load(p, 1.5)


def test_unfinished_recording_is_rejected():
    with pytest.raises(TrackError, match="떨어져"):
        build_centerline(oval()[:200])


def test_lap_counts_once_when_jittering_on_the_line():
    lap = LapCounter(60)
    t = 0
    for s in [59, 59.5, 0.2, 59.8, 0.3, *np.arange(1, 60, 1.0), 0.1, 59.9, 0.1, 59.9, 0.2]:
        lap.update(s % 60, t)
        t += 1
    assert lap.laps == 1 and len(lap.times) == 1
