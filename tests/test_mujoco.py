import math

import pytest

pytest.importorskip("mujoco")
pytest.importorskip("onnxruntime")
from k1_race import mujoco_k1  # noqa: E402

if not mujoco_k1.ASSETS.exists():
    pytest.skip("scripts/fetch_k1.sh 를 먼저 실행하세요", allow_module_level=True)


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
