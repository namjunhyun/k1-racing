"""가짜 K1과 실제 ROS 통신으로 노드를 시험한다. 이 PC 밖으로는 명령이 나가지 않는다."""
import json
import math
import os
import time

import pytest

os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
os.environ["ROS_DOMAIN_ID"] = "87"
rclpy = pytest.importorskip("rclpy")
pytest.importorskip("ai_sapiens_interfaces", reason="colcon build 뒤 source install/setup.bash 필요")

from ai_sapiens_interfaces.msg import ApiHeartbeat, ModeStatus  # noqa: E402
from ai_sapiens_interfaces.srv import SetModeByName  # noqa: E402
from geometry_msgs.msg import Twist  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.parameter import Parameter  # noqa: E402
from sensor_msgs.msg import Imu  # noqa: E402
from std_msgs.msg import Bool, Float32MultiArray  # noqa: E402

from k1_race.ros_node import RaceNode  # noqa: E402


class FakeK1(rclpy.node.Node):
    """하트비트가 0.2초 끊기면 권한을 거두고 선다. 실제 K1의 문서상 동작이다."""

    def __init__(self, track):
        super().__init__("fake_k1")
        self.x, self.y = track.to_xy(1.0)
        self.yaw, self.cmd, self.beat, self.sequence = float(track.heading(1.0)), Twist(), -math.inf, None
        self.mode, self.asked, self.tilt, self.walked, self.mute = "Velocity", [], 0.0, 0.0, set()
        self.obstacles = []
        self.create_subscription(Twist, "/cmd_vel", lambda m: setattr(self, "cmd", m), 1)
        self.create_subscription(ApiHeartbeat, "/ai_sapiens/api_heartbeat", self.on_beat, 1)
        self.create_service(SetModeByName, "/ai_sapiens/set_mode_by_name", self.on_mode)
        self.pubs = {k: self.create_publisher(t, n, 1) for k, t, n in (
            ("odom", Odometry, "/race/odom"), ("imu", Imu, "/imu_sensor_broadcaster/imu"),
            ("status", ModeStatus, "/ai_sapiens/mode_status"), ("operator", Bool, "/race/operator_stop"),
            ("obstacles", Float32MultiArray, "/race/obstacles"))}
        self.create_timer(0.02, self.tick)

    def on_beat(self, msg):
        if msg.sequence != self.sequence:
            self.beat, self.sequence = time.monotonic(), msg.sequence

    def on_mode(self, req, res):
        self.asked.append(req.mode_name)
        self.mode = res.active_mode = req.mode_name
        res.success = True
        return res

    @property
    def api(self):
        return time.monotonic() - self.beat < 0.2

    def tick(self):
        v = self.cmd.linear.x if self.api and self.mode == "Velocity" else 0.0
        w = 0.5 * self.cmd.angular.z if v else 0.0
        self.yaw += w * 0.02
        self.x += v * math.cos(self.yaw) * 0.02
        self.y += v * math.sin(self.yaw) * 0.02
        self.walked += v * 0.02
        odom, imu = Odometry(), Imu()
        odom.pose.pose.position.x, odom.pose.pose.position.y = float(self.x), float(self.y)
        odom.pose.pose.orientation.z, odom.pose.pose.orientation.w = math.sin(self.yaw / 2), math.cos(self.yaw / 2)
        odom.twist.twist.linear.x, odom.twist.twist.angular.z = float(v), float(w)
        imu.orientation.x, imu.orientation.w = math.sin(self.tilt / 2), math.cos(self.tilt / 2)
        status = ModeStatus(active_mode=self.mode, authority="API" if self.api else "RC", teleop_input_valid=True)
        for name, msg in (("odom", odom), ("imu", imu), ("status", status), ("operator", Bool()),
                          ("obstacles", Float32MultiArray(data=self.obstacles))):
            if name not in self.mute:
                self.pubs[name].publish(msg)


@pytest.fixture
def rig(track, robot, tmp_path, monkeypatch):
    monkeypatch.setenv("K1_PANEL_PASSWORD", "x")
    track.save(tmp_path / "track.json")
    (tmp_path / "robot.json").write_text(json.dumps(robot))
    rclpy.init()
    node = RaceNode(parameter_overrides=[
        Parameter("data_dir", value=str(tmp_path)), Parameter("robot_config", value=str(tmp_path / "robot.json")),
        Parameter("panel_host", value="127.0.0.1"), Parameter("panel_port", value=0)])
    k1 = FakeK1(track)
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    ex.add_node(k1)

    def wait(condition, seconds=5.0):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            ex.spin_once(timeout_sec=0.05)
            if condition():
                return True
        return False
    assert wait(lambda: node.core.supervisor.state == "READY"), node.core.supervisor.reason
    yield node, k1, wait, ex
    ex.shutdown()
    k1.destroy_node()
    node.destroy_node()
    rclpy.shutdown()


def test_waits_then_walks_then_stops(rig):
    node, k1, wait, _ = rig
    assert not wait(lambda: k1.walked > 0, 0.5)  # 시작 명령 전에는 안 움직인다
    node.core.start()
    assert wait(lambda: k1.walked > 2.0, 10)
    assert abs(node.core.plan.d) < 0.3
    node.core.stop()
    assert wait(lambda: k1.cmd.linear.x == 0.0 and node.core.supervisor.state == "SAFE_STOP", 1)


@pytest.mark.parametrize("lost", ["odom", "imu", "status", "operator"])
def test_lost_signal_stops(rig, lost):
    node, k1, wait, _ = rig
    node.core.start()
    assert wait(lambda: k1.walked > 0.2)
    k1.mute.add(lost)
    assert wait(lambda: k1.cmd.linear.x == 0.0 and node.core.supervisor.state == "SAFE_STOP", 1.5)
    k1.mute.clear()
    assert not wait(lambda: k1.cmd.linear.x != 0.0, 1.0)  # 돌아와도 스스로 출발하지 않는다


@pytest.mark.parametrize("how", ["silent", "broken"])
def test_no_obstacle_view_means_no_walking(rig, how):
    node, k1, wait, _ = rig
    node.core.start()
    assert wait(lambda: k1.walked > 0.2)
    if how == "silent":
        k1.mute.add("obstacles")
    else:
        k1.obstacles = [1.0, 2.0, 3.0]
    assert wait(lambda: k1.cmd.linear.x == 0.0, 3)
    assert node.core.plan.mode == "blind"


def test_dead_node_loses_authority(rig):
    node, k1, wait, ex = rig
    node.core.start()
    assert wait(lambda: k1.walked > 0.2)
    ex.remove_node(node)  # 노드가 멈춘 상황
    assert wait(lambda: not k1.api, 1)
    before = k1.walked
    assert not wait(lambda: k1.walked > before, 0.5)


def test_fall_requests_damping(rig):
    node, k1, wait, _ = rig
    node.core.start()
    assert wait(lambda: k1.walked > 0.2)
    k1.tilt = 1.5
    assert wait(lambda: "Damping" in k1.asked, 2)
    assert k1.cmd.linear.x == 0.0
