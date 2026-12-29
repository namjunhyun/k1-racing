import math

import mujoco
import numpy as np
from k1_race import venue
from k1_race.mapping import score


def test_score_ignores_only_rigid_offset():
    t = np.linspace(0, 10, 500)
    truth = np.column_stack([t, 3 * np.cos(t), 2 * np.sin(t), 0.1 * t])
    a = 0.7
    turn = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
    slam = np.column_stack([t, truth[:, 1:] @ turn.T + [5, -2, 1]])
    assert score(slam, truth)[0]["ate_rmse_m"] < 1e-9
    slam[:, 1:] *= 1.1  # 크기가 틀린 것은 오차로 남아야 한다
    assert score(slam, truth)[0]["ate_rmse_m"] > 0.1


def test_venue_leaves_room_and_rails_stay_outside():
    line = venue.track()
    for _, d in venue.CONES:  # 콘과 트랙 경계 사이로 몸이 지나갈 수 있다
        assert line.width_left + abs(d) - 0.2 > 2 * 0.35 + 0.3
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1, 1, 1])
    venue.build(spec)
    model = spec.compile()
    rails = [model.geom(i).pos[:2] for i in range(model.ngeom) if model.geom(i).name.startswith("rail")]
    assert len(rails) > 200
    assert min(abs(line.project(p)[1]) for p in rails) > line.width_left
