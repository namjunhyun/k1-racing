import math
import random

import pytest

from k1_race.localizer import GPS_TIMEOUT, SPEED_SCALE, Localizer

DT = 0.05


def walk(loc, seconds, start=0.0, speed=0.8, turn=0.0, noise=0.0, delay=0.0, gps=True, scale=SPEED_SCALE):
    """실제로 걷는 로봇을 흉내 낸다. 마지막 추정과 정답을 돌려준다."""
    rng = random.Random(0)
    x = y = yaw = v = 0.0
    trail, pose = [], None
    for k in range(round(seconds / DT)):
        t = start + k * DT
        v += (1 - math.exp(-DT / 0.4)) * (scale * speed - v)
        yaw += turn * DT
        x, y = x + v * math.cos(yaw) * DT, y + v * math.sin(yaw) * DT
        trail.append((x, y))
        loc.command(t, speed, 0.0)
        loc.imu(t, yaw, turn)
        if gps and k % 4 == 0:
            old = trail[max(0, len(trail) - 1 - round(delay / DT))]
            loc.gps(t, old[0] + rng.gauss(0, noise), old[1] + rng.gauss(0, noise), delay)
        pose = loc.step(t)
    return pose, (x, y)


@pytest.mark.parametrize("turn", [0.0, 0.3])
def test_follows_noisy_late_gps(turn):
    pose, truth = walk(Localizer(), 20, turn=turn, noise=0.03, delay=0.2)
    assert math.dist((pose.x, pose.y), truth) < 0.1


def test_corrects_wrong_speed_model():
    pose, truth = walk(Localizer(), 20, scale=0.6)  # 바닥이 미끄러워 명령보다 덜 나간다
    assert math.dist((pose.x, pose.y), truth) < 0.35


def test_silent_until_gps_and_imu():
    loc = Localizer()
    loc.imu(0.0, 0.0, 0.0)
    assert loc.step(0.0) is None
    loc.gps(0.0, 1.0, 2.0)
    pose = loc.step(0.05)
    assert (pose.x, pose.y) == (1.0, 2.0)


def test_lost_gps_goes_silent_then_starts_over():
    loc = Localizer()
    walk(loc, 3)
    pose, _ = walk(loc, GPS_TIMEOUT + 0.3, start=3.0, gps=False)
    assert pose is None
    loc.imu(9.0, 0.0, 0.0)
    loc.gps(9.0, 50.0, 60.0)
    pose = loc.step(9.0)
    assert math.dist((pose.x, pose.y), (50.0, 60.0)) < 0.1


def test_lost_imu_goes_silent():
    loc = Localizer()
    walk(loc, 1)
    loc.gps(1.3, 0.7, 0.0)
    assert loc.step(1.3) is None


def test_ignores_broken_values():
    loc = Localizer()
    walk(loc, 2)
    before = loc.x, loc.y, loc.yaw, loc.cmd
    loc.gps(2.0, math.nan, 0.0)
    loc.imu(2.0, math.inf, 0.0)
    loc.command(2.0, math.nan, 0.0)
    assert (loc.x, loc.y, loc.yaw, loc.cmd) == before


def test_yaw_offset_turns_the_heading():
    loc = Localizer(yaw_offset=math.pi / 2)
    loc.gps(0.0, 0.0, 0.0)
    for k in range(40):
        t = k * DT
        loc.imu(t, 0.0, 0.0)
        loc.command(t, 1.0, 0.0)
        pose = loc.step(t) or pose
    assert pose.y > 0.3 and abs(pose.x) < 1e-6
