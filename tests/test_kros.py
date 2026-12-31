import math

import numpy as np
import pytest

from k1_race import kros


@pytest.fixture
def ring(tmp_path, monkeypatch):
    """실제 좌표 대신 지름 20m 원으로 시험한다."""
    t = np.linspace(0, 2 * np.pi, 300, endpoint=False)
    unit = np.column_stack([np.cos(t), np.sin(t)])
    far = np.array([300000.0, 4000000.0])
    for name, r in (("inline", 8), ("outline", 12)):
        pts = far + r * unit
        np.savetxt(tmp_path / f"KROS_{name}_geo.txt", np.column_stack([np.arange(300), pts, 0 * t, 0 * t]), delimiter="\t")
    rows = np.zeros((300, 9))
    rows[:, 5:7] = far + 10 * unit
    np.savetxt(tmp_path / "KROS_centerline.csv", rows, delimiter=",", header="x", comments="")
    monkeypatch.setattr(kros, "DATA", tmp_path)


def test_cones_stand_on_the_real_fence(ring):
    line = kros.track(2.0)
    assert abs(line.length - 20 * math.pi) < 0.5 and np.abs(line.points.mean(0)).max() < 0.1
    back = np.array([line.to_xy(s, d) for s, d, _ in kros.cones(line)])
    assert np.hypot(*(back - kros.cone_xy()).T).max() < 0.05
    assert {round(abs(d)) for _, d, _ in kros.cones(line)} == {2}
