"""SLAM 결과를 모아 맵과 궤적으로 저장하고, 시뮬이면 정답과 비교한다.

  python3 -m k1_race.mapping runs/map1      끝낼 때는 Ctrl+C 또는 입력이 5초 끊길 때
"""
import math
import sys
import time
from pathlib import Path

import numpy as np


def align(est, ref):
    """est를 ref에 맞추는 평행이동과 회전(크기는 바꾸지 않는다)."""
    a, b = est - est.mean(0), ref - ref.mean(0)
    u, _, vt = np.linalg.svd(b.T @ a)
    fix = np.diag([1] * (len(u) - 1) + [np.sign(np.linalg.det(u @ vt))])
    rot = u @ fix @ vt
    return rot, ref.mean(0) - rot @ est.mean(0)


def score(slam, truth):
    """slam, truth: (N, 4) [t, x, y, z]. 전체를 한 번 맞춘 오차와, 출발만 맞췄을 때 끝의 오차."""
    ref = np.column_stack([np.interp(slam[:, 0], truth[:, 0], truth[:, k]) for k in (1, 2, 3)])
    est = slam[:, 1:]
    rot, move = align(est, ref)
    error = np.linalg.norm(est @ rot.T + move - ref, axis=1)
    return {"ate_rmse_m": float(np.sqrt((error**2).mean())), "ate_max_m": float(error.max()),
            "path_m": float(np.linalg.norm(np.diff(ref[::10], axis=0), axis=1).sum()), "poses": len(slam)}, rot, move


def main():
    import json

    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import PointCloud2
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rclpy.init()
    node = rclpy.create_node("map_recorder")
    slam, truth, voxels, last, clouds, first = [], [], {}, [math.inf], [0, 0], []

    def when(msg):
        return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9

    def odom(rows):
        def got(msg):
            p = msg.pose.pose.position
            rows.append((when(msg), p.x, p.y, p.z))
            if rows is slam:
                last[0] = time.monotonic()
        return got

    def cloud(msg):
        at = {f.name: f.offset for f in msg.fields}
        raw = np.frombuffer(msg.data, np.uint8).reshape(-1, msg.point_step)
        pts = np.column_stack([raw[:, at[k]:at[k] + 4].copy().view("f4") for k in "xyz"]).astype(float)
        keys, index = np.unique(np.floor(pts / 0.1).astype(np.int32), axis=0, return_index=True)
        for key, p in zip(map(tuple, keys), pts[index]):  # 10cm 칸마다 본 횟수를 센다
            n = voxels.get(key)
            voxels[key] = (p, 1 if n is None else n[1] + 1)
        clouds[0] += 1

    def raw(msg):
        clouds[1] += 1
        first.append((when(msg), len(msg.data)))
    node.create_subscription(Odometry, "/odometry", odom(slam), qos_profile_sensor_data)
    node.create_subscription(Odometry, "/ground_truth/odom", odom(truth), qos_profile_sensor_data)
    node.create_subscription(PointCloud2, "/cloud_registered", cloud, qos_profile_sensor_data)
    node.create_subscription(PointCloud2, "/velodyne_points", raw, qos_profile_sensor_data)
    try:
        while rclpy.ok() and time.monotonic() - last[0] < 5:
            rclpy.spin_once(node, timeout_sec=0.2)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    keep = np.array([p for p, n in voxels.values() if n >= 3])  # 지나간 상대 같은 잠깐 보인 점은 뺀다
    np.savez_compressed(out / "map.npz", points=keep, slam=np.array(slam), truth=np.array(truth))
    result = {"map_points": len(keep), "scans_registered": clouds[0], "scans_received": clouds[1]}
    if first:
        result["lidar_MB_per_s"] = sum(n for _, n in first) / 1e6 / max(0.1, first[-1][0] - first[0][0])
        result["scans_sent"] = 1 + round((first[-1][0] - first[0][0]) / 0.1)
    if len(slam) > 10 and len(truth) > 10:
        result.update(score(np.array(slam), np.array(truth))[0])
    (out / "result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
