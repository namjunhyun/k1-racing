import math

import pytest

from helpers import drive, progress
from k1_race.planner import LINE_MAX, Obstacle, Planner, racing_line
from k1_race.track import Track


def allow_passing(track, side="auto"):
    track.overtake_sectors[0].update(allow=True, side=side)


def off_line(track, robot, r):
    return abs(r["d"] - float(track._interp(r["s"], Planner(track, robot)._line)))


def test_follows_the_racing_line(track, robot):
    log = drive(track, robot, seconds=60)
    assert max(off_line(track, robot, r) for r in log[200::20]) < 0.2
    assert max(abs(r["d"]) for r in log) < LINE_MAX + 0.25
    assert progress(track, log) > 55
    assert {r["mode"] for r in log} == {"track"}


def test_recovers_from_offset_start(track, robot):
    log = drive(track, robot, seconds=15, d0=1.2)
    assert off_line(track, robot, log[-1]) < 0.15


def test_racing_line_only_where_bends_slow_us(track, robot):
    from k1_race.track import build_centerline
    q, bend = racing_line(track, robot["body_radius"])
    assert 0.3 < abs(q).max() <= LINE_MAX + 1e-6
    assert len(q) == len(bend) == len(track.points)
    a = [i * math.pi / 60 for i in range(120)]
    wide = Track.new(build_centerline([(40 * math.cos(t), 40 * math.sin(t)) for t in a]), 2.0, 2.0)
    assert not Planner(wide, robot)._line.any()


@pytest.mark.parametrize("d", [-0.4, 0.0, 0.4])
def test_passes_cone_with_clearance(track, robot, d):
    log = drive(track, robot, cones=[(10, d, 0.2)], seconds=25)
    assert progress(track, log) > 14
    assert min(r["room"] for r in log) > 0.4
    assert "avoid" in {r["mode"] for r in log}


def test_slalom(track, robot):
    log = drive(track, robot, cones=[(8, 0.5, 0.2), (12, -0.5, 0.2), (16, 0.5, 0.2)], seconds=35)
    assert progress(track, log) > 20
    assert min(r["room"] for r in log) > 0.05
    assert max(abs(r["d"]) for r in log) < 2.0 - robot["body_radius"] + 0.1


def test_wall_of_cones_stops_without_contact(track, robot):
    wall = [(10, d / 10, 0.2) for d in range(-20, 21, 5)]
    log = drive(track, robot, cones=wall, seconds=30)
    assert log[-1]["v"] == 0 and log[-1]["mode"] == "blocked"
    assert min(r["room"] for r in log) > 0.05


def test_follows_where_passing_is_not_allowed(track, robot):
    log = drive(track, robot, bots=[(4, 0, 0.5)], seconds=40)
    assert log[-1]["mode"] == "follow"
    assert log[-1]["v"] == pytest.approx(0.5, abs=0.1)
    assert all(b["bots"][0] > progress(track, log[: i + 1]) for i, b in enumerate(log) if i % 100 == 0)
    assert min(r["room"] for r in log) > 0.5


@pytest.mark.parametrize("side", ["auto", "left", "right"])
def test_overtakes_where_allowed(track, robot, side):
    allow_passing(track, side)
    log = drive(track, robot, bots=[(4, 0, 0.5)], seconds=35)
    assert progress(track, log) > log[-1]["bots"][0] + 1
    assert min(r["room"] for r in log) > 0.2
    beside = [r["d"] for r in log if abs(float(track.delta(r["s"], r["bots"][0]))) < 0.3]
    if side != "auto":
        assert beside and all((d > 0) == (side == "left") for d in beside)


def test_does_not_start_pass_without_advantage(track, robot):
    allow_passing(track)
    log = drive(track, robot, bots=[(4, 0, 1.05)], seconds=30)
    assert "overtake" not in {r["mode"] for r in log}


def test_does_not_start_pass_that_cannot_finish(track, robot):
    d = track.to_dict()
    base = d["overtake_sectors"][0]
    d["overtake_sectors"] = [{**base, "allow": True}, {**base, "allow": False, "start_xy": track.to_xy(5).tolist()}]
    log = drive(Track.from_dict(d, 1.5), robot, bots=[(4, 0, 0.5)], seconds=20)
    assert "overtake" not in {r["mode"] for r in log}


def test_robot_behind_does_not_stop_us(track, robot):
    planner = Planner(track, robot)
    x, y = track.to_xy(10)
    bx, by = track.to_xy(8.8)
    h = float(track.heading(10))
    import math
    plan = planner.plan(x, y, h, 1.0, [Obstacle(bx, by, 1.4 * math.cos(h), 1.4 * math.sin(h), 0.35)])
    assert plan.vx > 0.9


def test_slows_before_slow_sector(track, robot):
    d = track.to_dict()
    base = d["speed_sectors"][0]
    d["speed_sectors"] = [base, {**base, "v_max": 0.3, "start_xy": track.to_xy(15).tolist()}]
    slow = Track.from_dict(d, 1.5)
    log = drive(slow, robot, seconds=30)
    entry = next(r for r in log if r["s"] >= 15.05)
    assert entry["v"] <= 0.45


def test_faces_wrong_way_turns_in_place(track, robot):
    import math
    x, y = track.to_xy(5)
    plan = Planner(track, robot).plan(x, y, float(track.heading(5)) + math.pi * 0.9, 0.0, [])
    assert plan.vx <= 0.1 and abs(plan.wz) > 0.5


@pytest.mark.parametrize("d0", [-0.1, 0.0, 0.2])
def test_escapes_when_standing_right_at_a_cone(track, robot, d0):
    log = drive(track, robot, cones=[(10, 0.1, 0.2)], seconds=25, s0=9.2, d0=d0)
    assert progress(track, log) > 5
    assert min(r["room"] for r in log) > 0.05


def test_keeps_its_side_close_to_a_cone(track, robot):
    """상대 속도 잡음 때문에 콘 앞에서 좌우를 번복하면 콘 정면으로 간다."""
    import math
    import random
    allow_passing(track)
    rng = random.Random(0)
    planner = Planner(track, robot)
    sides = []
    for k in range(40):
        s = 7.0 + 0.03 * k
        x, y = track.to_xy(s, -0.75)
        h = float(track.heading(11))
        v = 0.46 + rng.gauss(0, 0.05)
        obs = [Obstacle(*track.to_xy(9.5, 0.2)), Obstacle(*track.to_xy(10.2 + 0.02 * k, -1.6), v * math.cos(h),
                                                          v * math.sin(h), 0.35)]
        sides.append(planner.plan(x, y, float(track.heading(s)), 0.6, obs).d_target > 0.2)
    assert len(set(sides)) == 1


def test_turn_speed_respects_measured_yaw_capacity(track, robot):
    p = Planner(track, robot)
    for kappa in (0.1, 0.3, 0.8, 2.0):
        v = float(p._turn_speed(kappa))
        assert v * kappa <= 1.02 * float(__import__("numpy").interp(v, p._yaw_v, p._yaw_w)) or v == 0.1
    assert p._turn_speed(0.8) < p._turn_speed(0.3) < p._turn_speed(0.1)


def test_sidestep_is_finished_despite_position_noise(track, robot):
    """MuJoCo에서 직진과 옆걸음을 번갈아 고르다 갇혔다."""
    import random
    rng = random.Random(0)
    p = Planner(track, robot)
    s, d, cone = 8.33, 1.16, Obstacle(*track.to_xy(9.13, 0.56), r=0.2)
    seen = []
    for _ in range(200):
        x, y = track.to_xy(s, d)
        q = p.plan(x + rng.gauss(0, .03), y + rng.gauss(0, .03), float(track.heading(s)), 0.0, [cone])
        if q.mode == "sidestep":
            break
    for _ in range(60):
        x, y = track.to_xy(s, d)
        q = p.plan(x + rng.gauss(0, .03), y + rng.gauss(0, .03), float(track.heading(s)), 0.0, [cone])
        seen.append((q.mode, round(q.d_target, 2)))
    assert set(seen) == {seen[0]} and seen[0][0] == "sidestep", set(seen)


def test_tight_cone_is_passed_slowly_not_blocked(track, robot):
    """원하는 여유는 안 나와도 최소 여유로 지날 수 있으면 멈춰 서지 않는다. MuJoCo에서 갇힌 자리다."""
    import random
    rng = random.Random(0)
    p = Planner(track, robot)
    s, d, cone = 28.35, 1.6, Obstacle(*track.to_xy(28.79, 0.59), r=0.2)
    for _ in range(60):
        x, y = track.to_xy(s, d)
        q = p.plan(x + rng.gauss(0, .03), y + rng.gauss(0, .03), float(track.heading(s)), 0.0, [cone])
        assert q.vx > 0.05, q.mode  # 선 자리에서 MPC의 첫 명령은 가속 한계 0.5 x 0.15초까지다
        gap = min(math.hypot(a - cone.x, b - cone.y) for a, b in q.path) - cone.r - robot["body_radius"]
        assert gap > 0.2


def test_can_stop_when_the_robot_ahead_falls(track, robot):
    """앞 로봇이 달리다 그 자리에 넘어져도 닿기 전에 선다."""
    robot = dict(robot, verified_vmax=2.0, decel=2.0)
    track.speed_sectors[0]["v_max"] = 2.0
    bot = [3.0, 0.0, 1.5]
    planner = Planner(track, robot)
    first = drive(track, robot, bots=[bot], seconds=12, planner=planner)[-1]
    assert first["v"] > 1.0
    gap = float(track.delta(first["bots"][0], first["s"]))
    a, lag = robot["decel"], 0.45
    assert gap - 0.7 + 1.5**2 / 8 > first["v"] * lag + first["v"] ** 2 / (2 * a)
