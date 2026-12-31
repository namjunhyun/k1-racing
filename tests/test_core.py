import csv
import math

import pytest

from k1_race.core import COLUMNS, RaceCore
from k1_race.planner import Obstacle
from k1_race.sim import Sim
from k1_race.track import TrackError


@pytest.fixture
def core(track, robot, tmp_path):
    track.overtake_sectors[0]["allow"] = True
    track.save(tmp_path / "track.json")
    core = RaceCore(tmp_path / "track.json", robot, tmp_path / "runs")
    yield core
    core.close()


def run(sim, seconds, until=None):
    for _ in range(round(seconds / 0.05)):
        out = sim.step()
        if until and out.state == until:
            break
    return out


def begin(core, **kw):
    sim = Sim(core, 1, **kw)
    sim.step()
    core.start()
    return sim


def test_two_laps_with_cones_and_rival(core):
    core.robot["race_laps"] = 2
    sim = begin(core, cones=[(15, 0.2, 0.2), (40, -0.3, 0.2)], rivals=[[6, 1.6, 0.5]])
    out = run(sim, 200, "SAFE_STOP")
    assert out.reason == "목표 랩 완료" and core.laps.laps == 2
    assert sim.contacts == 0


@pytest.mark.parametrize("fault,why", [
    ({"odom_age": 9}, "위치추정"), ({"operator_age": 9}, "정지 장치"), ({"rc_ok": False}, "RC"),
    ({"operator_stop": True}, "운영요원 정지"), ({"status_age": 9}, "상태"),
])
def test_fault_stops_and_stays_stopped(core, fault, why):
    sim = begin(core)
    run(sim, 8)
    assert sim.v > 0.5
    sim.faults = fault
    assert why in run(sim, 0.1).reason
    sim.faults = {}
    assert run(sim, 5).state == "SAFE_STOP" and sim.v < 0.01


def test_fall_get_up_resume(core):
    sim = begin(core)
    run(sim, 8)
    sim.fall()
    assert run(sim, 1).state == "FALLEN"
    assert run(sim, 20, "RACE").state == "RACE"
    run(sim, 5)
    assert sim.v > 0.5


def test_blind_robot_does_not_move(core):
    sim = begin(core)
    sim.blind = True
    run(sim, 5)
    assert sim.v < 0.01


def test_bad_sensor_values_never_reach_robot(core):
    sim = begin(core)
    run(sim, 5)
    sim.cones = [(math.nan, 0, 0.2)]
    for _ in range(80):
        out = sim.step()
        assert math.isfinite(out.vx) and math.isfinite(out.wz)
    assert sim.v < 0.1  # 콘 위치를 모르면 멈춘다
    sim.x = math.nan
    assert run(sim, 0.1).state == "SAFE_STOP"


def test_log_has_required_columns(core):
    sim = begin(core)
    run(sim, 3)
    core.close()
    rows = list(csv.DictReader(open(next(core.log_dir.glob("*.csv")), encoding="utf-8")))
    assert list(rows[0]) == COLUMNS
    assert 25 <= len(rows) <= 32  # 약 10Hz
    assert {r["status"] for r in rows} == {"stopped", "walking"}


def test_race_mode_blocks_edits(core):
    core.set_race_mode(True)
    for action in (lambda: core.set_track(core.track.to_dict()), core.record_start):
        with pytest.raises(PermissionError):
            action()


def test_params_change_live_but_line_does_not(core):
    sim = begin(core)
    run(sim, 8)
    d = core.track.to_dict()
    d["speed_sectors"][0]["v_max"] = 0.4
    core.set_track(d)
    run(sim, 5)
    assert sim.v == pytest.approx(0.4, abs=0.05)
    d["centerline"][5][0] += 0.2
    with pytest.raises(TrackError):
        core.set_track(d)


def test_record_track_while_walking(core, track):
    sim = Sim(core, 1)
    core.record_start()
    with pytest.raises(TrackError):
        core.start()
    for s in range(0, int(track.length * 5)):
        sim.x, sim.y = track.to_xy(s / 5)
        sim.step()
    core.record_finish()
    assert core.track.length == pytest.approx(track.length, rel=0.03)


def test_speed_command_shrinks_when_the_ground_makes_it_run_faster(core):
    """푹신한 땅에서 시킨 것보다 1.3배 빠르게 나가면 명령을 그만큼 줄인다. 느리다고 더 밀지는 않는다."""
    from types import SimpleNamespace as Fake
    for ratio, wanted in ((1.3, 2.0 / 1.3), (0.7, 2.0)):
        core._speed_at, core._sent, core._sent_avg, core._went_avg = None, 0.0, 0.0, 0.0
        core.plan, out = Fake(vx=2.0), 1.5
        for k in range(200):
            core.out = Fake(vx=out)
            out = core._speed_command(0.05 * k, ratio * core._sent)
        assert abs(out - wanted) < 0.1
