import math

import pytest

from k1_race import mujoco_k1


def test_walks_at_commanded_speed():
    k1 = mujoco_k1.K1()
    speed = []
    for i in range(400):
        k1.step((1.0, 0.0, 0.0))
        speed.append(k1.velocity[0])
    assert k1.tilt < 0.3
    assert sum(speed[200:]) / 200 == pytest.approx(1.0, abs=0.1)


def test_hitting_a_cone_is_reported():
    k1 = mujoco_k1.K1(cones=[(1.0, 0.0, 0.2)])
    hit = False
    for _ in range(200):
        k1.step((0.8, 0.0, 0.0))
        hit |= k1.touched
    assert hit


def test_left_turn_goes_left():
    k1 = mujoco_k1.K1()
    for _ in range(150):
        k1.step((0.5, 0.0, 1.0))
    assert 0.5 < k1.yaw < math.pi


def test_walks_over_small_bumps():
    k1 = mujoco_k1.K1(rough=0.03)
    for _ in range(400):
        k1.step((0.8, 0.0, 0.0))
    assert k1.tilt < 0.4 and k1.data.qpos[0] > 4


@pytest.mark.parametrize("push", [450, -450])
def test_official_getup_stands_up(push):
    k1 = mujoco_k1.K1(payload=0)
    for i in range(400):
        k1.data.xfrc_applied[k1.pelvis, :3] = k1.rot @ [push, 0, 0] if i < 25 else 0
        if k1.tilt > 1 and k1.mode == "Velocity":
            k1.set_mode("Damping")
        k1.step((0, 0, 0))
    assert k1.tilt > 1
    k1.set_mode("ReadyPose")
    for _ in range(180):
        k1.step((0, 0, 0))
    assert k1.set_mode("MimicGetUp")
    for _ in range(800):
        k1.step((0, 0, 0))
    assert k1.mode == "Velocity" and k1.tilt < 0.3
