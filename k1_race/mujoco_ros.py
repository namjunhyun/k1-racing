"""MuJoCo K1을 ROS 2에 연결한다. 라이다와 IMU를 내보내고 /cmd_vel로 걷는다.

  .venv/bin/python -m k1_race.mujoco_ros --drive      정해진 길을 따라 걸으며 맵을 딴다
  .venv/bin/python -m k1_race.mujoco_ros              /cmd_vel을 기다린다

내보내는 것: /velodyne_points(10Hz), /imu_sensor_broadcaster/imu(250Hz), /ground_truth/odom(50Hz, 채점용)
"""
import argparse
import math
import time

import mujoco
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import Imu, PointCloud2, PointField

from . import venue
from .core import load_robot
from .mujoco_k1 import BEAMS, K1, RAYS
from .planner import Obstacle, Planner
from .sim import ROBOT

SPIN = 0.1  # 라이다 한 바퀴 [s]
POINT = np.dtype([("x", "f4"), ("y", "f4"), ("z", "f4"), ("intensity", "f4"), ("ring", "u2"), ("time", "f4")])
FIELDS = [PointField(name=n, offset=POINT.fields[n][1], count=1,
                     datatype=PointField.UINT16 if n == "ring" else PointField.FLOAT32) for n in POINT.names]


class Bridge(Node):
    def __init__(self, drive=False, payload=None, seed=0, unwind=True):
        super().__init__("mujoco_k1")
        self.track = venue.track()
        start = self.track.length - 1.0
        pose = (*map(float, self.track.to_xy(start)), float(self.track.heading(start)))
        cones = venue.cones()
        kw = {} if payload is None else {"payload": payload}
        self.k1 = K1(cones, venue=venue.build, pose=pose, **kw)
        self.k1.on_physics = self.physics
        self.rng = np.random.default_rng(seed)
        self.cloud = self.create_publisher(PointCloud2, "/velodyne_points", 5)
        self.imu = self.create_publisher(Imu, "/imu_sensor_broadcaster/imu", qos_profile_sensor_data)
        self.truth = self.create_publisher(Odometry, "/ground_truth/odom", 10)
        self.create_subscription(Twist, "/cmd_vel", self.on_cmd, 1)
        self.cmd, self.cmd_at = (0.0, 0.0, 0.0), -math.inf
        self.start = self.get_clock().now().nanoseconds
        self.ticks, self.done, self.parts, self.scan_from = 0, 0, [], 0.0
        self.columns = RAYS.reshape(-1, len(BEAMS), 3)
        if drive:
            self.robot, self.yaw_fix = load_robot(ROBOT), 0.0
            self.planner = Planner(self.track, self.robot)
            self.cones = [Obstacle(x, y, 0, 0, r) for x, y, r in cones]
        self.unwind = unwind
        self.drive, self.walked, self.last_s = drive, -1.0, None

    def on_cmd(self, msg):
        self.cmd = (msg.linear.x, msg.linear.y, msg.angular.z)
        self.cmd_at = self.k1.data.time

    def stamp(self, t):
        return Time(nanoseconds=self.start + round(t * 1e9)).to_msg()

    def physics(self):
        """물리 2ms마다. 라이다가 도는 만큼만 쏘고, IMU는 4ms마다 보낸다."""
        self.ticks += 1
        t, per = self.k1.data.time, self.k1.model.opt.timestep
        if self.ticks % 2 == 0:
            self.send_imu(t)
        upto = min(len(self.columns), round((t - self.scan_from) / SPIN * len(self.columns)))
        if upto > self.done:
            rays = self.columns[self.done:upto].reshape(-1, 3)
            pts = self.k1.scan(self.rng, rays=rays)
            part = np.zeros(len(pts), POINT)
            if self.unwind:
                # IMU는 골반, 라이다는 상체에 있다. 걸을 때 허리가 돌므로 허리 관절각만큼 되돌려 골반 방향으로 맞춘다.
                a = float(self.k1.data.joint("waist_yaw_joint").qpos[0]) + self.rng.normal(0, 0.002)
                c, s = math.cos(a), math.sin(a)
                pts = pts @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
            part["x"], part["y"], part["z"] = pts.T
            index = np.nonzero(self.k1.scan_hit)[0]
            part["ring"], part["intensity"] = index % len(BEAMS), 50
            # 이 묶음은 모두 지금 자세에서 쐈다.
            part["time"] = max(t - self.scan_from, per)
            self.parts.append(part)
            self.done = upto
        if self.done == len(self.columns):
            data = np.concatenate(self.parts)
            msg = PointCloud2(height=1, width=len(data), fields=FIELDS, is_dense=True, point_step=POINT.itemsize,
                              row_step=data.nbytes)
            msg.header.stamp, msg.header.frame_id = self.stamp(self.scan_from), "velodyne"
            msg.data = data.tobytes()
            self.cloud.publish(msg)
            self.parts, self.done, self.scan_from = [], 0, t

    def send_imu(self, t):
        d, msg = self.k1.data, Imu()
        msg.header.stamp, msg.header.frame_id = self.stamp(t), "imu_link"
        q = d.sensor("imu_quat").data
        # 잡음은 흔한 MEMS IMU 수준으로 정했다. K1의 실제 값은 받아서 잰다.
        w = d.sensor("imu_gyro").data + self.rng.normal(0, 0.005, 3)
        a = d.sensor("imu_acc").data + self.rng.normal(0, 0.05, 3)
        msg.orientation.w, msg.orientation.x, msg.orientation.y, msg.orientation.z = map(float, q)
        msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = map(float, w)
        msg.linear_acceleration.x, msg.linear_acceleration.y, msg.linear_acceleration.z = map(float, a)
        self.imu.publish(msg)

    def step(self):
        k1 = self.k1
        x, y, z = map(float, k1.data.qpos[:3])
        if self.drive:
            if k1.data.time < 3:  # IMU 초기화를 위해 잠깐 서 있는다
                self.cmd = (0.0, 0.0, 0.0)
            elif round(k1.data.time / k1.policy.dt) % 3 == 0:
                turn = float(k1.gyro[2])
                plan = self.planner.plan(x, y, k1.yaw, k1.velocity[0], self.cones, turn)
                # core.py와 같은 회전 보정. K1은 회전 명령을 절반쯤만 따라온다.
                fix = self.yaw_fix + self.robot["wz_ki"] * (plan.wz - turn) * 3 * k1.policy.dt
                self.yaw_fix = min(1.0, max(-1.0, fix))
                self.cmd = (min(plan.vx, self.cmd[0] + 0.03), plan.vy, self.robot["wz_ff"] * plan.wz + self.yaw_fix)
                if self.last_s is not None:
                    self.walked += float(self.track.delta(plan.s, self.last_s))
                self.last_s = plan.s
        elif k1.data.time - self.cmd_at > 1.0:  # K1도 1초 끊기면 선다
            self.cmd = (0.0, 0.0, 0.0)
        k1.step(self.cmd)
        msg = Odometry()
        msg.header.stamp, msg.header.frame_id, msg.child_frame_id = self.stamp(k1.data.time), "world", "pelvis"
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        p.x, p.y, p.z = map(float, k1.data.qpos[:3])
        q.w, q.x, q.y, q.z = map(float, k1.data.qpos[3:7])
        msg.twist.twist.linear.x, msg.twist.twist.linear.y = map(float, k1.velocity)
        self.truth.publish(msg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drive", action="store_true")
    ap.add_argument("--laps", type=float, default=1.05)
    ap.add_argument("--payload", type=float)
    ap.add_argument("--raw-lidar", action="store_true", help="허리 회전을 되돌리지 않은 점구름을 낸다")
    args = ap.parse_args()
    rclpy.init()
    node = Bridge(args.drive, args.payload, unwind=not args.raw_lidar)
    print(f"트랙 {node.track.length:.1f}m", flush=True)
    begin, late, touched = time.monotonic(), 0.0, 0
    try:
        while rclpy.ok():
            node.step()
            touched += node.k1.touched
            rclpy.spin_once(node, timeout_sec=0)
            wait = begin + node.k1.data.time - time.monotonic()
            late = max(late, -wait)
            if wait > 0:
                time.sleep(wait)
            if node.k1.tilt > 1.0:
                print("넘어짐", flush=True)
                break
            if args.drive and node.walked >= args.laps * node.track.length:
                break
    except KeyboardInterrupt:
        pass
    print(f"끝: {node.k1.data.time:.1f}초, {node.walked:.1f}m, 콘 접촉 {touched}, 실시간보다 늦은 최대 {late:.2f}초", flush=True)
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == "__main__":
    main()
