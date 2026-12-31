import math

import numpy as np
import pytest

from k1_race.lidar import FALLEN, ROBOT, Tracker, detect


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


def test_robot_touching_a_cone_or_another_robot_is_separated():
    # 팔까지의 폭 0.7m, 그 위로 좁은 머리
    body = [q for y in (.45, 1.2) for q in ((4, y, .35, 1.0), (4, y, .15, 1.4))]
    found, _ = detect(cloud([*body, (4, 1.8, .2, .7)]), (0, 0))
    robots = sorted(o[1] for o in found if o[2] == ROBOT)
    assert robots == pytest.approx([.45, 1.2], abs=0.2)
    assert all(o[2] <= ROBOT for o in found)


def test_robot_that_vanishes_nearby_is_kept_as_fallen_until_it_stands_up():
    tracker = Tracker()
    for k in range(10):
        tracker.update(k * .1, [(1.5 + .05 * k, 0, ROBOT)], (0, 0))
    for k in range(10, 60):
        out = tracker.update(k * .1, [], (0, 0))
    xs = [o.x for o in out]  # 어느 쪽으로 넘어졌는지 모르므로 1.95m 앞뒤를 모두 막는다
    assert min(xs) < 1.3 and max(xs) > 2.6 and all(o.speed == 0 for o in out)
    for k in range(60, 65):
        out = tracker.update(k * .1, [(2.1, 0, ROBOT)], (0, 0))
    assert len(out) == 1 and out[0].r == ROBOT


def test_hidden_or_far_robot_is_not_taken_as_fallen():
    tracker = Tracker()
    for k in range(10):
        tracker.update(k * .1, [(1.2, 0, ROBOT), (2.3, 0, ROBOT), (6, 3, ROBOT)], (0, 0))
    for k in range(10, 40):
        out = tracker.update(k * .1, [(1.2, 0, ROBOT)], (0, 0))
    assert [o.r for o in out if o.r > ROBOT] == []


def test_low_wide_cluster_is_a_fallen_robot_but_a_half_hidden_cone_is_not():
    lying = [(3.6, y, .2, .4) for y in (-.5, -.25, 0, .25, .5)]
    found, _ = detect(cloud([*lying, (4, 2.5, .2, .35)]), (0, 0))
    assert [o[2] for o in sorted(found, key=lambda o: o[1])] == [FALLEN, 0.2]


def test_fallen_robot_is_not_dragged_by_the_part_still_visible():
    tracker = Tracker()
    for k in range(5):
        tracker.update(k * .1, [(2.0, 0, FALLEN)], (0, 0))
    for k in range(5, 30):
        out = tracker.update(k * .1, [(2.5, 0, .2)], (0, 0))
    assert len(out) == 1 and out[0].r == FALLEN and abs(out[0].x - 2.0) < 0.05


def test_robot_walking_past_a_fallen_one_does_not_erase_it():
    tracker = Tracker()
    for k in range(5):
        tracker.update(k * .1, [(2.0, 0, FALLEN)], (0, 0))
    for k in range(5, 40):
        out = tracker.update(k * .1, [(.6 + .1 * k, .8, ROBOT)], (0, 0))
    assert sorted(o.r for o in out) == [ROBOT, FALLEN]


def test_robot_that_got_up_and_left_leaves_no_ghost():
    """넘어졌던 로봇이 떠난 뒤에도 자리를 비우지 않아 빈 길 앞에서 멈춰 섰다."""
    tracker = Tracker()
    for k in range(10):
        tracker.update(k * .1, [(1.5, 0, ROBOT)], (0, 0))
    for k in range(10, 40):
        tracker.update(k * .1, [], (0, 0))
    for k in range(40, 90):
        out = tracker.update(k * .1, [(2.3 + .1 * (k - 40), 0, ROBOT)], (0, 0))
    assert [o.r for o in out] == [ROBOT]


def test_robot_seen_falling_stops_where_it_fell():
    tracker = Tracker()
    for k in range(15):
        tracker.update(k * .1, [(2 + .07 * k, 0, ROBOT)], (0, 0))
    for k in range(15, 20):
        tracker.update(k * .1, [(3.3, 0, FALLEN)], (0, 0))
    for k in range(20, 28):
        out = tracker.update(k * .1, [], (0, 0))
    assert out[0].r == FALLEN and abs(out[0].x - 3.3) < 0.1
