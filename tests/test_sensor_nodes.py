"""가상 센서와 실제 ROS 통신으로 위치추정과 라이다 노드를 시험한다. 이 PC 밖으로는 나가지 않는다."""
import math
import os
import time

import numpy as np
import pytest

os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
os.environ["ROS_DOMAIN_ID"] = "87"
import rclpy  # noqa: E402
from geometry_msgs.msg import PointStamped  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from rclpy.duration import Duration  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from sensor_msgs.msg import Imu, JointState, PointCloud2, PointField  # noqa: E402
from std_msgs.msg import Float32MultiArray  # noqa: E402

from k1_race.lidar_node import LidarNode, read_cloud, to_map, unwind  # noqa: E402
from k1_race.localizer_node import LocalizerNode  # noqa: E402

MOUNT = (0.0, 0.0, 0.66)
PELVIS = 0.79


def message(pts, extra=6, after=None):
    """벨로다인처럼 뒤에 다른 값(강도 등)이 붙은 점구름. after는 점마다의 time 값."""
    pts = np.asarray(pts, np.float32).reshape(-1, 3)
    step = 12 + extra
    raw = np.zeros((len(pts), step), np.uint8)
    raw[:, :12] = pts.view(np.uint8).reshape(-1, 12)
    fields = [PointField(name=n, offset=4 * i, datatype=PointField.FLOAT32, count=1) for i, n in enumerate("xyz")]
    if after is not None:
        raw[:, 12:16] = np.asarray(after, np.float32).reshape(-1, 1).view(np.uint8)
        fields.append(PointField(name="time", offset=12, datatype=PointField.FLOAT32, count=1))
    return PointCloud2(height=1, width=len(pts), fields=fields, point_step=step, row_step=step * len(pts),
                       data=raw.tobytes(), is_dense=True)


def quat(roll, pitch, yaw):
    (cr, sr), (cp, sp), (cy, sy) = ((math.cos(a / 2), math.sin(a / 2)) for a in (roll, pitch, yaw))
    return (sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy)


def cloud(cones, x, y, yaw, roll=0.0, pitch=0.0, seed=0):
    """(x, y, yaw)에 선 로봇의 라이다가 보는 점. 바닥과 콘 앞면."""
    rng = np.random.default_rng(seed)
    ground = np.column_stack([rng.uniform(-9, 9, (3000, 2)) + (x, y), np.zeros(3000)])
    parts = [ground]
    for cx, cy, r in cones:
        a = math.atan2(y - cy, x - cx) + rng.uniform(-1.3, 1.3, 80)
        parts.append(np.column_stack([cx + r * np.cos(a), cy + r * np.sin(a), rng.uniform(0, .7, 80)]))
    # to_map은 높이를 골반 기준으로 돌려주므로 골반 높이만큼 내려 넣고 거꾸로 돌린다.
    world = np.vstack(parts) - (0, 0, PELVIS)
    zero, _ = to_map(np.zeros((1, 3)), quat(roll, pitch, yaw), x, y, yaw, MOUNT)
    axes = to_map(np.eye(3), quat(roll, pitch, yaw), x, y, yaw, MOUNT)[0] - zero
    return (world - zero) @ axes.T


def test_reads_points_and_drops_nan():
    pts = np.array([[1, 2, 3], [np.nan, 0, 0], [4, 5, 6]], float)
    got, after = read_cloud(message(pts))
    assert np.allclose(got, [[1, 2, 3], [4, 5, 6]]) and after.tolist() == [0, 0]
    assert read_cloud(message(pts, after=[0, .05, .1]))[1] == pytest.approx([0, .1])


def test_rejects_cloud_without_xyz():
    msg = message(np.zeros((3, 3)))
    msg.fields = msg.fields[:2]
    with pytest.raises(ValueError):
        read_cloud(msg)


def test_tilt_and_heading_are_undone():
    # 앞으로 10도 숙이면 센서 앞쪽 점은 실제로 더 낮다.
    p, at = to_map(np.array([[2.0, 0, 0]]), quat(0, math.radians(10), 0), 0, 0, 0, (0, 0, 0))
    assert p[0, 2] == pytest.approx(-2 * math.sin(math.radians(10)))
    # 왼쪽을 보고 서면 센서 앞쪽 점은 트랙의 +y에 있다. IMU 방향이 틀려도 위치추정 방향을 쓴다.
    p, at = to_map(np.array([[2.0, 0, 0]]), quat(0, 0, 1.0), 5, 5, math.pi / 2, (0.1, 0, 0))
    assert p[0, :2] == pytest.approx([5, 7.1]) and at == pytest.approx([5, 5.1])


def test_waist_turn_is_undone():
    # 허리가 왼쪽으로 돌면 정면의 콘이 라이다에는 오른쪽에 보인다.
    a = math.radians(19)
    seen = np.array([[5 * math.cos(a), -5 * math.sin(a), 0.3]])
    assert unwind(seen, a)[0] == pytest.approx([5, 0, 0.3])
    assert unwind(np.repeat(seen, 2, 0), np.array([a, 0]))[1] == pytest.approx(seen[0])


@pytest.fixture
def rig():
    rclpy.init()
    nodes = [LocalizerNode(), LidarNode(), rclpy.create_node("fake_sensors")]
    ex = SingleThreadedExecutor()
    for n in nodes:
        ex.add_node(n)
    fake, got = nodes[2], {}
    fake.create_subscription(Odometry, "/race/odom", lambda m: got.update(odom=m), 1)
    fake.create_subscription(Float32MultiArray, "/race/obstacles", lambda m: got.update(obstacles=list(m.data)), 1)
    pubs = {"gps": fake.create_publisher(PointStamped, "/gps/position", 1),
            "imu": fake.create_publisher(Imu, "/imu_sensor_broadcaster/imu", 1),
            "joints": fake.create_publisher(JointState, "/joint_states", 1),
            "points": fake.create_publisher(PointCloud2, "/velodyne_points", 1)}

    def run(seconds, x=3.0, y=-1.0, yaw=0.8, cones=((5.0, 1.0, .2),), mute=(), few=False, swing=0.0, late=0.0):
        got.clear()
        end, k = time.monotonic() + seconds, 0
        while time.monotonic() < end:
            stamp = fake.get_clock().now().to_msg()
            imu = Imu()
            imu.header.stamp = stamp
            roll, pitch = 0.03 * math.sin(k), 0.04 * math.cos(k)
            imu.orientation.x, imu.orientation.y, imu.orientation.z, imu.orientation.w = quat(roll, pitch, yaw)
            gps = PointStamped()
            gps.header.stamp, gps.point.x, gps.point.y = stamp, x, y
            msgs = {"imu": imu, "gps": gps}
            waist = swing * math.sin(1.7 * k)
            pts = unwind(cloud(cones, x, y, yaw, roll, pitch, k), -waist)
            msgs["joints"] = JointState(name=["left_knee_joint", "waist_yaw_joint"], position=[9.0, waist])
            msgs["joints"].header.stamp = (fake.get_clock().now() - Duration(seconds=late)).to_msg()
            msgs["points"] = message(pts[:100] if few else pts)
            msgs["points"].header.stamp = stamp
            for name, msg in msgs.items():
                if name not in mute:
                    pubs[name].publish(msg)
            k += 1
            stop = time.monotonic() + 0.1
            while time.monotonic() < stop:
                ex.spin_once(timeout_sec=0.01)
        return got
    yield run
    ex.shutdown()
    for n in nodes:
        n.destroy_node()
    rclpy.shutdown()


def test_finds_cone_in_track_coordinates(rig):
    got = rig(2.5)
    p = got["odom"].pose.pose.position
    assert math.dist((p.x, p.y), (3, -1)) < 0.05
    x, y, vx, vy, r = got["obstacles"]
    assert math.dist((x, y), (5, 1)) < 0.15 and (vx, vy) == (0, 0) and r == pytest.approx(0.2)


def test_cone_stays_put_while_waist_swings(rig):
    x, y, *_ = rig(2.5, swing=0.3)["obstacles"]
    assert math.dist((x, y), (5, 1)) < 0.15


def test_clear_ground_reports_empty_list(rig):
    assert rig(2.0, cones=())["obstacles"] == []


def test_lost_gps_silences_both(rig):
    rig(2.0)
    rig(1.6, mute=("gps",))
    got = rig(0.5, mute=("gps",))
    assert "odom" not in got and "obstacles" not in got


@pytest.mark.parametrize("bad", [dict(mute=("points",)), dict(few=True), dict(mute=("joints",)), dict(late=0.5)])
def test_blind_lidar_is_not_reported_as_clear(rig, bad):
    rig(2.0)
    rig(0.4, **bad)
    got = rig(0.6, **bad)
    assert "odom" in got and "obstacles" not in got
