"""위치추정 노드. /gps/position(트랙 좌표, PointStamped)과 IMU를 받아 /race/odom을 낸다.

GPS나 IMU가 끊기면 아무것도 내지 않는다. 레이스 노드가 0.5초 뒤 안전정지한다.
"""
import math
import time

import rclpy
from geometry_msgs.msg import PointStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu

from .localizer import Localizer


class LocalizerNode(Node):
    def __init__(self, **kw):
        super().__init__("k1_localizer", **kw)
        self.core = Localizer(self.declare_parameter("yaw_offset", 0.0).value)
        self.pub = self.create_publisher(Odometry, "/race/odom", 1)
        self.create_subscription(PointStamped, "/gps/position", self.on_gps, qos_profile_sensor_data)
        self.create_subscription(Imu, "/imu_sensor_broadcaster/imu", self.on_imu, qos_profile_sensor_data)
        self.create_subscription(Twist, "/cmd_vel", self.on_cmd, 1)
        self.ok = None
        # 시스템 시계가 바뀌어도 멈추지 않는 시계를 쓴다.
        self.create_timer(0.05, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def on_cmd(self, msg):
        self.core.command(time.monotonic(), msg.linear.x, msg.linear.y)

    def on_imu(self, msg):
        q = msg.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        self.core.imu(time.monotonic(), yaw, msg.angular_velocity.z)

    def on_gps(self, msg):
        sent = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        delay = self.get_clock().now().nanoseconds * 1e-9 - sent
        self.core.gps(time.monotonic(), msg.point.x, msg.point.y, delay)

    def tick(self):
        pose = self.core.step(time.monotonic())
        if (pose is not None) != self.ok:
            self.ok = pose is not None
            self.get_logger().info("위치 추정 중" if self.ok else "GPS나 IMU를 기다리는 중")
        if pose is None:
            return
        out = Odometry()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id, out.child_frame_id = "map", "base_link"
        out.pose.pose.position.x, out.pose.pose.position.y = pose.x, pose.y
        out.pose.pose.orientation.z, out.pose.pose.orientation.w = math.sin(pose.yaw / 2), math.cos(pose.yaw / 2)
        out.twist.twist.linear.x, out.twist.twist.linear.y = pose.vx, pose.vy
        out.twist.twist.angular.z = pose.wz
        self.pub.publish(out)


def main():
    rclpy.init()
    node = LocalizerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
