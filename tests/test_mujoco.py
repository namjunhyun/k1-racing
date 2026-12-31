import math

import numpy as np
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


def test_grass_bench_ground_really_sinks_and_has_holes():
    from k1_race.bench import grass
    deep = {}
    for soft in (0, 150, 50):
        k1 = mujoco_k1.K1((), rough=0.04, friction=0.4, seed=1)
        before = k1.model.hfield_data.copy() * k1.model.hfield_size[0, 2]
        grass(k1, soft, 0.08 if not soft else 0, 1)
        sink = []
        k1.on_physics = lambda: sink.append(max((-float(q) for q in k1.data.contact.dist[:k1.data.ncon]), default=0))
        for i in range(200):
            k1.step((min(1.0, 0.02 * i), 0, 0))
        deep[soft] = float(np.quantile(sink, 0.9))
        if not soft:
            after = k1.model.hfield_data * k1.model.hfield_size[0, 2]
            assert np.ptp(after) > np.ptp(before) + 0.05
    assert deep[0] < 0.005 and 0.01 < deep[150] < 0.04 < deep[50] < 0.12, deep


def test_lidar_finds_a_rival_shaped_like_a_real_k1():
    """상대가 단순한 모형이 아니라 공식 K1 모양이어도 로봇으로 찾는다."""
    import mujoco
    from k1_race.lidar import ROBOT, detect

    def add(spec):
        other = mujoco.MjSpec.from_file(str(mujoco_k1.ASSETS / mujoco_k1.MODEL))
        spec.worldbody.add_frame().attach_body(other.body("pelvis"), "r_", "")
    k1 = mujoco_k1.K1((), venue=add)
    m, d, rng = k1.model, k1.data, np.random.default_rng(0)
    for g in range(m.ngeom):
        if m.body(m.geom_bodyid[g]).name.startswith("r_"):
            m.geom_group[g] = 0  # 라이다가 보는 모둠
    at = m.jnt_qposadr[m.body_jntadr[m.body("r_pelvis").id]]
    d.qpos[[m.joint(f"r_{j}").qposadr[0] for j in k1.policy.joints]] = k1.policy.default
    for dist in (0.8, 2, 5, 11):
        for a in np.linspace(0, 2 * math.pi, 8, endpoint=False):
            x, y = dist * math.cos(a), dist * math.sin(a)
            d.qpos[at:at + 7] = [x, y, d.qpos[2], math.cos(a), 0, 0, math.sin(a)]
            mujoco.mj_forward(m, d)
            head = d.body("payload")
            found, _ = detect(k1.scan(rng) @ head.xmat.reshape(3, 3).T + head.xpos, head.xpos[:2])
            assert any(math.dist(q[:2], (x, y)) < 0.25 and q[2] == ROBOT for q in found), (dist, a, found)
