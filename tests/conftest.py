import numpy as np
import pytest

from k1_race.track import Track, build_centerline


def oval(a=14.0, b=7.0, n=300):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([a * np.cos(t), b * np.sin(t)])


@pytest.fixture
def robot():
    return {"verified_vmax": 1.5, "wz_command_max": 1.8, "wz_ff": 1.6, "wz_ki": 1.5,
            "yaw_capacity": [[0.0, 1.0], [0.5, 0.9], [1.0, 0.55], [1.5, 0.2]], "body_radius": 0.35, "accel": 0.5, "decel": 1.0,
            "race_laps": 10, "require_operator_link": True}


@pytest.fixture
def track():
    t = Track.new(build_centerline(oval()), 2.0, 2.0)
    t.speed_sectors[0].update(v_max=1.2)
    return t
