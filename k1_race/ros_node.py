"""K1과 레이스 코어를 잇는 ROS 2 노드.

명령 계산, 하트비트, 명령 발행이 한 타이머에 있다. 계산이 멈추면 하트비트도 멈추고,
0.2초 뒤 K1이 스스로 API 권한을 거둔다.
"""
import math
import os
import time

import rclpy
from ai_sapiens_interfaces.msg import ApiHeartbeat, ModeStatus
from ai_sapiens_interfaces.srv import SetModeByName
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu
from std_msgs.msg import Bool, Float32MultiArray

from .core import RaceCore, Sensors, load_robot
from .panel import serve
from .planner import Obstacle
from .supervisor import Inputs
from .track import TrackError


class RaceNode(Node):
    def __init__(self, **kw):
        super().__init__("k1_race", **kw)

        def param(name, default):
            return self.declare_parameter(name, default).value
        folder = os.path.expanduser(param("data_dir", "~/k1_race_data"))
        self.core = RaceCore(os.path.join(folder, "track.json"), load_robot(param("robot_config", "config/robot.json")),
                             os.path.join(folder, "runs"))
        self.panel = serve(self.core, param("panel_host", "0.0.0.0"), param("panel_port", 8080),
                           os.environ.get("K1_PANEL_PASSWORD", ""))
        self.got = {}  # 이름 -> (받은 시각, 메시지)
        for kind, topic, name in ((Odometry, "/race/odom", "odom"), (Float32MultiArray, "/race/obstacles", "obstacles"),
                                  (Imu, "/imu_sensor_broadcaster/imu", "imu"),
                                  (ModeStatus, "/ai_sapiens/mode_status", "status"),
                                  (Bool, "/race/operator_stop", "operator")):
            self.create_subscription(kind, topic, lambda msg, name=name: self.got.update({name: (time.monotonic(), msg)}),
                                     qos_profile_sensor_data)
        self.cmd = self.create_publisher(Twist, "/cmd_vel", 1)
        self.beat = self.create_publisher(ApiHeartbeat, "/ai_sapiens/api_heartbeat", 1)
        self.modes = self.create_client(SetModeByName, "/ai_sapiens/set_mode_by_name")
        self.sequence = 0
        self.last_state = None
        # 시스템 시계가 뒤로 바뀌어도 하트비트가 멈추지 않게 단조 시계를 쓴다.
        self.create_timer(0.05, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def _read(self, name, now):
        at, msg = self.got.get(name, (-math.inf, None))
        return now - at, msg

    def sensors(self, now):
        odom_age, odom = self._read("odom", now)
        imu_age, imu = self._read("imu", now)
        status_age, status = self._read("status", now)
        operator_age, operator = self._read("operator", now)
        obstacle_age, raw = self._read("obstacles", now)
        link = Inputs(odom_age=odom_age, imu_age=imu_age, operator_age=operator_age, status_age=status_age,
                      operator_stop=bool(operator and operator.data))
        if imu:
            q, w = imu.orientation, imu.angular_velocity
            norm = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w
            up = 1 - 2 * (q.x * q.x + q.y * q.y) / norm if norm > 0.5 else math.nan
            link.tilt = math.acos(min(1.0, max(-1.0, up))) if math.isfinite(up) else math.nan
            link.gyro = math.hypot(w.x, w.y, w.z)
        if status:
            link.mode, link.authority, link.rc_ok = status.active_mode, status.authority, status.teleop_input_valid
        out = Sensors(obstacle_age=obstacle_age, link=link)
        if odom:
            p, q, t = odom.pose.pose.position, odom.pose.pose.orientation, odom.twist.twist
            out.x, out.y, out.v, out.wz = p.x, p.y, t.linear.x, t.angular.z
            out.yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        if raw is not None:
            if len(raw.data) % 5:
                out.obstacle_age = math.inf  # 형식이 깨진 메시지는 못 본 것으로 친다
            else:
                out.obstacles = [Obstacle(*raw.data[k:k + 5]) for k in range(0, len(raw.data), 5)]
        return out

    def tick(self):
        now = time.monotonic()
        out = self.core.tick(now, self.sensors(now))
        cmd = Twist()
        cmd.linear.x, cmd.linear.y, cmd.angular.z = float(out.vx), float(out.vy), float(out.wz)
        self.cmd.publish(cmd)
        self.sequence = (self.sequence + 1) % 2**32
        beat = ApiHeartbeat(sequence=self.sequence)
        beat.header.stamp = self.get_clock().now().to_msg()
        self.beat.publish(beat)
        if out.mode_request:
            if self.modes.service_is_ready():
                self.modes.call_async(SetModeByName.Request(mode_name=out.mode_request)).add_done_callback(self._mode_done)
            else:
                self.get_logger().error("K1 모드 전환 서비스가 없습니다")
        if (out.state, out.reason) != self.last_state:
            self.last_state = (out.state, out.reason)
            self.get_logger().info(f"{out.state}: {out.reason}")

    def _mode_done(self, future):
        result = future.result()
        if result and not result.success:
            self.get_logger().warning(f"모드 전환 거부: {result.message}")

    def destroy_node(self):
        self.panel.shutdown()
        self.panel.server_close()
        self.core.close()
        super().destroy_node()


def main():
    rclpy.init()
    try:
        node = RaceNode()
    except (OSError, ValueError, KeyError, TrackError) as exc:
        rclpy.shutdown()
        raise SystemExit(f"시작할 수 없습니다: {exc}") from None
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
