import random

import numpy as np

from helpers import drive
from k1_race.field import LANES, ROW, Pack, boundary
from k1_race.lidar import CONE
from k1_race.planner import Obstacle, Planner
from k1_race.sim import demo_track


def test_pack_keeps_apart_and_spreads_out():
    track = demo_track()
    grid = [(30 - (k // 3) * ROW, LANES[k % 3]) for k in range(16)]
    pack = Pack(track, grid, random.Random(3), fall_rate=0.0)
    for _ in range(2400):
        pack.step(0.05, 0.0, 9.0, 0.0)  # 우리는 트랙 밖에 있다
        ds = np.abs(track.delta(pack.s[:, None], pack.s))
        dd = np.abs(pack.d[:, None] - pack.d)
        close = (ds < 0.5) & (dd < 0.5) & ~np.eye(16, dtype=bool)
        assert not close.any()
    assert np.abs(pack.d).max() <= 1.7 + 1e-6
    assert np.ptp(pack.s) > 15 and pack.s.min() > 40


def test_fallen_rival_lies_still_and_gets_up():
    pack = Pack(demo_track(), [(30, 0.0)], random.Random(0), fall_rate=1.0)
    while not pack.falls:
        pack.step(0.05, 0.0, 9.0, 0.0)
    pack.fall_rate, at = 0.0, pack.s[0]
    for _ in range(100):
        pack.step(0.05, 0.0, 9.0, 0.0)
    assert pack.s[0] == at and pack.down[0] > 0
    for _ in range(300):
        pack.step(0.05, 0.0, 9.0, 0.0)
    assert pack.down[0] == 0 and pack.s[0] > at + 1


def test_boundary_cones_do_not_change_the_plan(robot):
    track = demo_track()
    planner = Planner(track, robot)
    cones = [Obstacle(*track.to_xy(s, d), r=CONE) for s, d, _ in boundary(track)]
    x, y = track.to_xy(5.0, 0.0)
    plan = planner.plan(x, y, float(track.heading(5.0)), 0.8, cones)
    assert plan.mode == "track" and plan.vx > 0.6


def test_keeps_pace_behind_a_robot_that_blocks_the_whole_width(robot):
    track = demo_track()
    log = drive(track, robot, bots=[(3.0, d, 0.6) for d in (-1.3, 0.0, 1.3)], seconds=30)
    late = [q["v"] for q in log[400:]]
    assert min(q["room"] for q in log) > 0.2
    assert sum(late) / len(late) > 0.5 and min(late) > 0.35


def test_a_rival_with_a_free_road_goes_fast_on_the_straight_and_slows_in_the_bend():
    track = demo_track()
    pack = Pack(track, [(30, 0.0)], random.Random(0), speed=(2.0, 2.0), fall_rate=0.0)
    v = []
    for _ in range(3000):
        pack.step(0.05, 0.0, 9.0, 0.0)
        v.append(pack.v[0])
    assert max(v[400:]) > 1.95 and min(v[400:]) < 0.8 * max(v[400:])
