import math
from dataclasses import replace

import pytest

from k1_race.supervisor import Inputs, Supervisor

OK = Inputs(vx=1.0, wz=0.2, odom_age=0, imu_age=0, operator_age=0, status_age=0, mode="Velocity", authority="API",
            rc_ok=True)


class Rig:
    def __init__(self, robot):
        self.sup, self.now, self.out = Supervisor(robot), 0.0, None

    def run(self, seconds, inputs=OK):
        for _ in range(max(1, round(seconds / 0.05))):
            self.now += 0.05
            self.out = self.sup.step(self.now, inputs)
        return self.out


@pytest.fixture
def rig(robot):
    return Rig(robot)


@pytest.fixture
def racing(rig):
    rig.run(0.1)
    rig.sup.start()
    assert rig.run(4).state == "RACE"
    return rig


def test_no_motion_before_start(rig):
    out = rig.run(5)
    assert (out.state, out.vx, out.wz) == ("READY", 0, 0)


def test_start_pressed_before_checks_is_not_remembered(rig):
    rig.sup.start()
    rig.run(1, replace(OK, rc_ok=False))
    assert rig.run(1).state == "READY"


@pytest.mark.parametrize("fault", [
    {"odom_age": 0.6}, {"imu_age": 0.3}, {"operator_age": 0.6}, {"operator_stop": True}, {"status_age": 0.6},
    {"rc_ok": False}, {"authority": "MANUAL"}, {"tilt": math.nan}, {"vx": math.nan}, {"wz": math.inf}, {"vy": math.nan},
    {"finished": True},
])
def test_fault_latches_safe_stop(racing, fault):
    out = racing.run(0.05, replace(OK, **fault))
    assert (out.state, out.vx, out.wz) == ("SAFE_STOP", 0, 0)
    assert racing.run(5).state == "SAFE_STOP"  # 원인이 사라져도 스스로 출발하지 않는다
    racing.sup.start()
    assert racing.run(0.1).state == "RACE"


def test_stop_beats_simultaneous_start(racing):
    racing.sup.start()
    racing.sup.stop("패널 정지")
    out = racing.run(0.05)
    assert (out.state, out.reason) == ("SAFE_STOP", "패널 정지")


def test_start_refused_while_fault_remains(racing):
    bad = replace(OK, operator_age=9)
    racing.run(0.1, bad)
    racing.sup.start()
    assert racing.run(0.1, bad).state == "SAFE_STOP"
    assert racing.run(1).state == "SAFE_STOP"


def test_limits_speed_and_acceleration(rig, robot):
    rig.run(0.1)
    rig.sup.start()
    fast = replace(OK, vx=9, wz=-9)
    rig.run(0.05, fast)
    assert rig.run(1.0, fast).vx == pytest.approx(0.5, abs=0.06)
    out = rig.run(10, fast)
    assert (out.vx, out.wz) == (robot["verified_vmax"], -1.8)


def test_goes_backwards_only_while_sidestepping(racing):
    assert racing.run(3, replace(OK, vx=-1.0, vy=0.0)).vx == 0
    assert racing.run(1, replace(OK, vx=-1.0, vy=0.2)).vx == pytest.approx(-0.3)


def test_short_tilt_is_not_a_fall(racing):
    assert racing.run(0.1, replace(OK, tilt=1.2)).state == "RACE"


def lie(racing, tilt=1.5):
    down = replace(OK, tilt=tilt, gyro=0.0)
    assert racing.run(0.4, down).state == "FALLEN"
    return down


def request_until(rig, inputs, wanted, seconds):
    for _ in range(round(seconds / 0.05)):
        if rig.run(0.05, inputs).mode_request == wanted:
            return True
    return False


def test_gets_up_and_resumes(racing):
    down = lie(racing)
    assert racing.out.vx == 0
    assert request_until(racing, replace(down, mode="Damping"), "ReadyPose", 3)
    assert request_until(racing, replace(down, mode="ReadyPose"), "MimicGetUp", 5)
    racing.run(3, replace(down, mode="MimicGetUp"))
    assert racing.out.state == "GETUP" and racing.out.vx == 0
    assert racing.run(2).state == "RACE"


def test_waits_while_still_tumbling(racing):
    down = lie(racing)
    assert racing.run(5, replace(down, gyro=3.0, mode="Damping")).state == "FALLEN"


def test_asks_for_help_after_three_failures(racing):
    down = lie(racing)
    out = racing.run(100, replace(down, mode="Damping"))
    assert out.state == "SAFE_STOP" and "구난" in out.reason


@pytest.mark.parametrize("how", ["panel", "operator", "rc"])
def test_stop_during_get_up_prevents_resume(racing, how):
    down = replace(lie(racing), mode="Damping")
    racing.run(1.5, down)
    if how == "panel":
        racing.sup.stop("패널 정지")
        racing.run(0.05, down)
    else:
        racing.run(0.05, replace(down, **({"operator_stop": True} if how == "operator" else {"rc_ok": False})))
    out = racing.run(10)
    assert out.state == "SAFE_STOP" and out.vx == 0


def test_rc_damping_is_never_fought(racing):
    out = racing.run(0.05, replace(OK, mode="Damping"))
    assert (out.state, out.vx, out.mode_request) == ("SAFE_STOP", 0, None)
    racing.sup.start()
    out = racing.run(1, replace(OK, mode="Damping"))
    assert out.state == "SAFE_STOP" and out.mode_request is None


def test_ready_needs_walking_mode(rig):
    assert rig.run(1, replace(OK, mode="ReadyPose")).state == "IDLE"
