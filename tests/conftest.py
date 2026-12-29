import numpy as np
import pytest

from k1_race.track import Track, build_centerline


def oval(a=14.0, b=7.0, n=300):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([a * np.cos(t), b * np.sin(t)])


@pytest.fixture
def robot():
    return {"verified_vmax": 1.5, "wz_max": 1.0, "body_radius": 0.35, "accel": 0.5, "decel": 1.0,
            "race_laps": 10, "require_operator_link": True}


@pytest.fixture
def track():
    t = Track.new(build_centerline(oval()), 2.0, 2.0)
    t.speed_sectors[0].update(v_max=1.2)
    return t
