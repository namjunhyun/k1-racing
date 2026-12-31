import math

import numpy as np
import pytest

from k1_race.core import load_robot
from k1_race.mpc import MPC, N

ROBOT = load_robot("config/robot.json")

PATH = np.column_stack([np.arange(0, 8, .2), np.zeros(40)])


def drive(pts, obstacles=(), steps=60, cap=1.0, stop=99):
    mpc, z = MPC(ROBOT), np.zeros(5)
    trail = []
    for _ in range(steps):
        rest = pts[int(np.hypot(*(pts - z[:2]).T).argmin()):]
        vx, wz, _ = mpc.solve(z, rest if len(rest) > 6 else pts[-7:], cap, stop, obstacles)
        z = mpc._step(z, (vx, wz))
        trail.append(z.copy())
    return np.array(trail)


def test_follows_straight_path_up_to_speed_limit():
    trail = drive(PATH, steps=30)
    assert trail[-1, 3] == pytest.approx(1.0, abs=0.05) and abs(trail[:, 1]).max() < 0.02
    assert trail[:, 3].max() <= 1.001


def test_bends_around_cone_on_the_path_side():
    pts = np.column_stack([PATH[:, 0], 0.9 * np.exp(-((PATH[:, 0] - 4) / 1.5) ** 2)])
    trail = drive(pts, [(4, 0, 0, 0, .85)], 45)
    assert np.hypot(trail[:, 0] - 4, trail[:, 1]).min() > 0.8
    assert trail[-1, 0] > 4.5


def test_stops_before_limit():
    mpc = MPC(ROBOT)
    _, _, path = mpc.solve([0, 0, 0, 0.8, 0], PATH, 1.0, 1.2, ())
    assert len(path) == N + 1 and path[-1, 0] < 1.3 and path[-1, 3] < 0.2


def test_turn_limit_shrinks_with_speed():
    pts = np.column_stack([3 * np.sin(np.linspace(0, 1.5, 30)), 3 - 3 * np.cos(np.linspace(0, 1.5, 30))])
    _, wz, _ = MPC(ROBOT).solve([0, 0, 0, 1.0, 0], pts, 1.0, 99, ())
    assert 0 < wz <= np.interp(1.0, *np.array(ROBOT["yaw_capacity"]).T) + 0.02


def test_neighbour_does_not_push_it_over_the_track_edge():
    """오른쪽 끝 0.05m 안을 달리는데 왼쪽 옆 로봇이 더 넓은 여유를 바란다."""
    def lowest(sides):
        mpc, z, low = MPC(ROBOT), np.array([0, 0, 0, .8, 0]), 0
        for k in range(40):
            pts = PATH + [z[0], 0]
            vx, wz, _ = mpc.solve(z, pts, .8, 99, [(.8 * k * .15 + .3, .8, .8, 0, 1.4)], sides)
            z = mpc._step(z, (vx, wz))
            low = min(low, z[1])
        return low
    room = (np.full(40, .05), np.full(40, 3.0))
    assert lowest(None) < -0.2
    assert lowest(room) > -0.12
