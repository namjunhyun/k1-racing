"""라이다 노드. 점구름에서 콘과 로봇을 찾아 /race/obstacles로 낸다. 찾는 일은 lidar.py가 한다.

위치, IMU, 허리 각도, 점구름 중 하나라도 없거나 점이 너무 적으면 아무것도 내지 않는다.
빈 목록은 "장애물 없음"이라는 뜻이므로, 못 본 것과 섞이면 안 된다.

IMU는 골반에, 라이다는 상체에 있다. 걸을 때 허리가 돌므로 /joint_states의 허리 각도로 점을 골반 방향으로 되돌린다.
한 바퀴(0.1초) 동안에도 허리가 5도쯤 돌기 때문에, 점마다 time 값이 있으면 그 점을 찍은 순간의 각도를 쓴다.

ponytail: 한 바퀴 동안 골반이 움직이고 도는 것은 무시한다. 빨라지면 위치도 점마다 맞춰야 한다.
"""
import math
import time
from collections import deque

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState, PointCloud2, PointField
from std_msgs.msg import Float32MultiArray

from .lidar import Tracker, detect

STALE = 0.3         # 위치와 IMU가 이보다 오래되면 쓰지 않는다 [s]
MIN_CLOUD = 500     # 이보다 적으면 라이다가 가렸거나 고장 난 것으로 본다
WAIST_GAP = 0.05    # 점을 찍은 시각과 허리 각도의 시각이 이보다 어긋나면 쓰지 않는다 [s]


def read_cloud(msg):
    """PointCloud2 -> (N, 3) 점, (N,) 한 바퀴 시작부터 지난 시간[s]. time이 없으면 0. 형식이 다르면 ValueError."""
    where = {f.name: f for f in msg.fields}
    if any(k not in where or where[k].datatype != PointField.FLOAT32 for k in "xyz"):
        raise ValueError("점구름에 float32 x, y, z가 없습니다")
    n = msg.width * msg.height
    if msg.height != 1 and msg.row_step != msg.width * msg.point_step:
        raise ValueError("줄 끝에 빈칸이 있는 점구름은 지원하지 않습니다")
    order = ">" if msg.is_bigendian else "<"
    names = [k for k in ("x", "y", "z", "time") if k in where and where[k].datatype == PointField.FLOAT32]
    kind = np.dtype({"names": names, "formats": [order + "f4"] * len(names), "offsets": [where[k].offset for k in names],
                     "itemsize": msg.point_step})
    raw = np.frombuffer(bytes(msg.data), kind, n)
    pts = np.column_stack([raw[k].astype(float) for k in "xyz"])
    after = raw["time"].astype(float) if "time" in names else np.zeros(n)
    ok = np.isfinite(pts).all(1) & np.isfinite(after)
    return pts[ok], after[ok]


def unwind(pts, waist):
    """상체 방향의 점을 골반 방향으로 되돌린다. waist는 허리가 왼쪽으로 돈 각도[rad], 하나 또는 점마다."""
    c, s = np.cos(waist), np.sin(waist)
    return np.column_stack([c * pts[:, 0] - s * pts[:, 1], s * pts[:, 0] + c * pts[:, 1], pts[:, 2]])


def to_map(pts, quat, x, y, yaw, mount):
    """센서 좌표 점을 트랙 좌표로. 기울기는 IMU(quat: x, y, z, w), 방향과 위치는 위치추정을 쓴다."""
    qx, qy, qz, qw = quat
    roll = math.atan2(2 * (qw * qx + qy * qz), 1 - 2 * (qx * qx + qy * qy))
    pitch = math.asin(min(1.0, max(-1.0, 2 * (qw * qy - qz * qx))))
    (cr, sr), (cp, sp), (cy, sy) = ((math.cos(a), math.sin(a)) for a in (roll, pitch, yaw))
    rot = np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                    [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                    [-sp, cp * sr, cp * cr]])
    at = rot @ np.asarray(mount, float) + [x, y, 0.0]
    return pts @ rot.T + at, at[:2]


class LidarNode(Node):
    def __init__(self, **kw):
        super().__init__("k1_lidar", **kw)
        topic = self.declare_parameter("points_topic", "/velodyne_points").value
        # 허리 관절 이름. 라이다를 골반에 달았으면 빈 문자열로 둔다.
        self.joint = self.declare_parameter("waist_joint", "waist_yaw_joint").value
        # 허리가 0도일 때 골반에서 본 라이다 위치 [m]. 장착한 뒤 재서 바꾼다.
        self.mount = list(self.declare_parameter("mount", [0.0, 0.0, 0.66]).value)
        if len(self.mount) != 3:
            raise ValueError("mount는 [x, y, z]여야 합니다")
        self.tracker = Tracker()
        self.odom = deque(maxlen=40)  # (메시지 시각, 받은 시각, x, y, yaw)
        self.imu = None               # (받은 시각, quat)
        self.waist = deque(maxlen=1000)  # (메시지 시각, 각도). 1kHz로 1초
        self.waist_at = -math.inf
        self.why = None
        self.pub = self.create_publisher(Float32MultiArray, "/race/obstacles", 1)
        self.create_subscription(Odometry, "/race/odom", self.on_odom, qos_profile_sensor_data)
        self.create_subscription(Imu, "/imu_sensor_broadcaster/imu", self.on_imu, qos_profile_sensor_data)
        if self.joint:
            # 1kHz로 오므로 대기열을 짧게 둔다. 길면 바쁜 컴퓨터에서 밀려 늘 예전 각도만 보게 된다. 빈 곳은 보간한다.
            self.create_subscription(JointState, "/joint_states", self.on_joints, qos_profile_sensor_data)
        self.create_subscription(PointCloud2, topic, self.on_points, qos_profile_sensor_data)

    @staticmethod
    def _stamp(msg):
        return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def on_odom(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.odom.append((self._stamp(msg), time.monotonic(), p.x, p.y, yaw))

    def on_imu(self, msg):
        q = msg.orientation
        self.imu = time.monotonic(), (q.x, q.y, q.z, q.w)

    def on_joints(self, msg):
        if self.joint not in msg.name:
            return
        i, at = msg.name.index(self.joint), self._stamp(msg)
        if i >= len(msg.position) or not math.isfinite(msg.position[i]):
            return
        if self.waist and at < self.waist[-1][0]:  # 시스템 시계가 뒤로 갔다. 예전 시각과 섞지 않는다.
            self.waist.clear()
        self.waist.append((at, msg.position[i]))
        self.waist_at = time.monotonic()

    def _waist(self, when, now):
        """when(점마다의 시각)의 허리 각도. 믿을 수 없으면 None."""
        if not self.joint:
            return 0.0
        if not self.waist or now - self.waist_at > STALE:
            return None
        at, angle = np.array(self.waist).T
        if when.min() < at[0] - WAIST_GAP or when.max() > at[-1] + WAIST_GAP:
            return None
        return np.interp(when, at, angle)

    def on_points(self, msg):
        why = self._handle(msg)
        if why != self.why:
            self.why = why
            self.get_logger().info(why or "장애물을 찾는 중")

    def _handle(self, msg):
        """장애물을 낸다. 못 내면 이유를 돌려준다."""
        now = time.monotonic()
        if not self.odom or now - self.odom[-1][1] > STALE:
            return "위치추정을 기다리는 중"
        if self.imu is None or now - self.imu[0] > STALE:
            return "IMU를 기다리는 중"
        try:
            pts, after = read_cloud(msg)
        except ValueError as exc:
            return str(exc)
        if len(pts) < MIN_CLOUD:
            return f"점이 너무 적습니다({len(pts)}개). 라이다를 확인하세요"
        at = self._stamp(msg)
        waist = self._waist(at + after, now)
        if waist is None:
            return "허리 각도를 기다리는 중(없거나 라이다와 시각이 어긋남)"
        pts = unwind(pts, waist)
        # 라이다도 허리와 함께 돈다. 한 바퀴의 가운데 각도로 본다.
        mount = unwind(np.array([self.mount]), float(np.mean(waist)))[0]
        # 점을 찍은 시각에 가장 가까운 위치를 쓴다.
        at += float(np.mean(after))
        _, _, x, y, yaw = min(self.odom, key=lambda o: abs(o[0] - at))
        pts, sensor = to_map(pts, self.imu[1], x, y, yaw, mount)
        found, _ = detect(pts, sensor)
        out = self.tracker.update(now, found, sensor)
        self.pub.publish(Float32MultiArray(data=[float(v) for o in out for v in (o.x, o.y, o.vx, o.vy, o.r)]))
        return None


def main():
    rclpy.init()
    node = LidarNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
