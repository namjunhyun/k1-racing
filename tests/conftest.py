import importlib.util
from pathlib import Path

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


# 준비 안 된 시험은 아예 수집하지 않는다. 파일 전체를 skip하면 ROS의 pytest 플러그인이 나머지 수집까지 멈춘다.
def _ready(*names):
    return all(importlib.util.find_spec(n) for n in names)


collect_ignore = []
if not (_ready("mujoco", "onnxruntime") and (Path(__file__).parent.parent / "external" / "ai_sapiens").exists()):
    collect_ignore.append("test_mujoco.py")
if not _ready("rclpy", "ai_sapiens_interfaces"):
    collect_ignore += ["test_ros_node.py", "test_sensor_nodes.py"]


def pytest_report_header():
    return f"준비가 안 돼 뺀 시험: {', '.join(collect_ignore) or '없음'}"
