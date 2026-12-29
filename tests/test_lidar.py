import math

import numpy as np
import pytest

from k1_race.lidar import ROBOT, Tracker, detect


def cloud(things, slope=0.0, seed=0):
    """원기둥 (x, y, r, 높이)의 앞면과 바닥 점. 라이다는 원점 위 1.4m."""
    rng = np.random.default_rng(seed)
    ground = rng.uniform(-10, 10, (4000, 2))
    pts = [np.column_stack([ground, ground[:, 0] * slope])]
    for x, y, r, h in things:
        a = math.atan2(-y, -x) + rng.uniform(-1.3, 1.3, 80)
        px = x + r * np.cos(a)
        pts.append(np.column_stack([px, y + r * np.sin(a), px * slope + rng.uniform(0, h, 80)]))
    pts = np.vstack(pts)
    return pts + rng.normal(0, 0.02, pts.shape)


@pytest.mark.parametrize("slope", [0.0, 0.1])
def test_finds_cone_and_robot(slope):
    found, _ = detect(cloud([(4, 1, .2, .7), (6, -1, .35, 1.4)], slope), (0, 0))
    assert len(found) == 2
    cone, robot = sorted(found)
    assert math.dist(cone[:2], (4, 1)) < 0.12 and cone[2] == 0.2
    assert math.dist(robot[:2], (6, -1)) < 0.12 and robot[2] == ROBOT


def test_empty_ground_has_no_obstacles():
    assert detect(cloud([]), (0, 0))[0] == []


def test_speed_of_moving_robot_and_still_cone():
    tracker = Tracker()
    for k in range(25):
        t = k * 0.1
        found, _ = detect(cloud([(4, 1, .2, .7), (3 + 0.6 * t, -1, .35, 1.4)], seed=k), (0, 0))
        out = tracker.update(t, found, (0, 0))
    cone, robot = sorted(out, key=lambda o: o.r)
    assert cone.speed == 0 and robot.vx == pytest.approx(0.6, abs=0.15)


def test_near_cone_is_remembered_but_vanished_far_cone_is_forgotten():
    tracker = Tracker()
    for k in range(5):
        tracker.update(k * .1, [(1.2, 0, .2), (6, 0, .2)], (0, 0))
    for k in range(5, 30):
        out = tracker.update(k * .1, [], (0, 0))
    assert [round(o.x, 1) for o in out] == [1.2]
