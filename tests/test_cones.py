import math
import random
from dataclasses import replace

import numpy as np
import pytest

from k1_race.cones import ConeMap, PoseFix, center
from k1_race.core import RaceCore
from k1_race.field import boundary
from k1_race.lidar import CONE
from k1_race.planner import Obstacle
from k1_race.sim import Sim, demo_track
from k1_race.track import Track, TrackError


def lap(track, rng, drop=0.0):
    """비뚤비뚤 걸은 길과 흔들린 콘."""
    s = np.arange(0, track.length, 0.3)
    walked = track.to_xy(s, 0.8 * np.sin(s / 4))
    cones = [track.to_xy(a, d) + rng.normal(0, 0.05, 2) for a, d, _ in boundary(track) if rng.random() >= drop]
    return walked, np.array(cones)


@pytest.mark.parametrize("drop", [0.0, 0.15])
def test_center_line_from_cones(drop):
    track = demo_track()
    walked, cones = lap(track, np.random.default_rng(1), drop)
    line, left, right = center(walked, np.vstack([cones, [[0, 0], [40, 40]]]))  # 엉뚱한 콘 둘
    off = [abs(track.project(p)[1]) for p in line]
    assert np.mean(off) < 0.08 and max(off) < 0.35
    assert 1.6 < left < 1.95 and 1.6 < right < 1.95
    assert math.dist(line[0], track.points[0]) < 0.5  # 출발선은 그대로다


def test_one_sided_cones_are_rejected():
    track = demo_track()
    walked, cones = lap(track, np.random.default_rng(1))
    with pytest.raises(TrackError):
        center(walked, [c for c in cones if track.project(c)[1] > 0])


def test_map_ignores_robots_and_glimpses():
    m = ConeMap()
    for k in range(30):
        m.add([Obstacle(1 + 0.02 * (k % 3), 2, r=CONE), Obstacle(5, 5, r=0.35)] + [Obstacle(8, 8, r=CONE)] * (k == 0))
    assert len(m.cones()) == 1 and math.dist(m.cones()[0], (1.02, 2)) < 0.02


def test_pose_fix_pulls_back_a_drifting_pose():
    track = demo_track()
    cones = np.array([track.to_xy(s, d) for s, d, _ in boundary(track)])
    fix, worst = PoseFix(cones), 0.0
    for k in range(600):
        true = track.to_xy(k * 0.1)
        a, move = 0.0002 * k, np.array([0.002, -0.0015]) * k  # 한 바퀴에 1.5m, 7도 밀린다
        rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        near = cones[np.hypot(*(cones - true).T) < 10]
        fix.update([Obstacle(*(rot @ c + move), r=CONE) for c in near])
        worst = max(worst, math.dist(fix.pose(*(rot @ true + move), 0.0)[:2], true))
    assert worst < 0.15


def test_recorded_lap_makes_a_track_from_cones(robot, tmp_path):
    truth = demo_track()
    core = RaceCore(tmp_path / "track.json", robot, tmp_path)
    sim = Sim(core)
    core.tick(0.0, sim.core.sensors)
    core.record_start()
    rng = np.random.default_rng(0)
    walked, cones = lap(truth, rng)
    q = replace(core.sensors, link=replace(core.sensors.link, odom_age=0.0), obstacle_age=0.0)
    for k, p in enumerate(walked):
        for j in range(6):
            seen = cones[np.hypot(*(cones - p).T) < 8]
            core.tick(k + j / 10, replace(q, x=p[0], y=p[1], obstacles=[Obstacle(*c, r=CONE) for c in seen]))
    core.record_finish()
    assert core.line_from.startswith("콘")
    assert max(abs(truth.project(p)[1]) for p in core.track.points) < 0.35
    again = Track.load(tmp_path / "track.json", robot["verified_vmax"])
    assert len(again.cones) == len(cones) and again.width_left == pytest.approx(core.track.width_left)
