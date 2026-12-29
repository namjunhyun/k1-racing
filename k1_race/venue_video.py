"""경기장 주행과 SLAM 맵을 나란히 담은 영상.  .venv/bin/python -m k1_race.venue_video runs/map1

왼쪽은 sim_slam.sh와 같은 주행을 다시 돌린 것이고, 오른쪽은 그때 딴 맵을 로봇이 본 만큼 드러낸 것이다.
"""
import math
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np
import rclpy
from PIL import Image, ImageDraw, ImageFont

from .clip import FONT
from .mapping import score
from .mujoco_ros import Bridge

W, H, FAST = 960, 720, 4


def main():
    out = Path(sys.argv[1])
    z = np.load(out / "map.npz")
    slam, truth = z["slam"], z["truth"]
    result, rot, move = score(slam, truth)
    pts = z["points"] @ rot.T + move  # 보기 좋게 시뮬 좌표로 돌린다
    pts = pts[(np.abs(pts[:, 0]) < 32) & (np.abs(pts[:, 1]) < 24)]
    est = np.column_stack([slam[:, 0] - truth[0, 0], slam[:, 1:] @ rot.T + move])
    pixel = np.stack([(pts[:, 0] + 32) / 64 * (W - 1), (24 - pts[:, 1]) / 48 * (H - 1)], 1).astype(int)
    level = np.clip((pts[:, 2] + 0.4) / 2.4, 0, 1)[:, None]
    color = ((1 - level) * [50, 80, 130] + level * [250, 220, 90]).astype(np.uint8)
    seen_at = np.full(len(pts), np.inf)
    for t, x, y, _ in est[::60]:  # 로봇에서 12m 안에 처음 들어온 때
        new = np.isinf(seen_at) & (np.hypot(pts[:, 0] - x, pts[:, 1] - y) < 12)
        seen_at[new] = t
    order = np.argsort(pts[:, 2])
    pixel, color, seen_at = pixel[order], color[order], seen_at[order]

    rclpy.init()
    node = Bridge(True)
    k1 = node.k1
    k1.on_physics = None
    k1.model.vis.global_.offwidth, k1.model.vis.global_.offheight = W, H
    k1.model.geom("floor").rgba = [.62, .68, .76, 1]
    renderer, cam, options = mujoco.Renderer(k1.model, H, W, max_geom=9000), mujoco.MjvCamera(), mujoco.MjvOption()
    options.geomgroup[3] = 0
    cam.distance, cam.elevation, cam.azimuth = 6.5, -20, math.degrees(k1.yaw)
    font = ImageFont.truetype(FONT, 26, index=1)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                           f"{2 * W}x{H}", "-r", "25", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "26",
                           str(out / "venue.mp4")], stdin=subprocess.PIPE)
    n = 0
    while node.walked < 1.05 * node.track.length and k1.tilt < 1:
        node.step()
        n += 1
        turn = (math.degrees(k1.yaw) - cam.azimuth + 180) % 360 - 180
        cam.azimuth += 0.02 * turn
        if n % (2 * FAST):
            continue
        t = k1.data.time
        cam.lookat[:] = [*k1.data.qpos[:2], 0.7]
        renderer.update_scene(k1.data, cam, options)
        left = renderer.render()
        right = np.full((H, W, 3), (14, 19, 27), np.uint8)
        now = seen_at <= t
        right[pixel[now, 1], pixel[now, 0]] = color[now]
        image = Image.fromarray(np.concatenate([left, right], 1))
        draw = ImageDraw.Draw(image)
        line = est[est[:, 0] <= t][::20]
        if len(line) > 1:
            draw.line([(W + (x + 32) / 64 * W, (24 - y) / 48 * H) for _, x, y, _ in line], fill=(255, 90, 77), width=4)
        draw.rectangle([0, 0, 2 * W, 44], fill=(16, 20, 28))
        draw.text((12, 5), f"MuJoCo K1, {FAST}배속  {t:5.1f}초  {max(0, node.walked):5.1f}m", font=font, fill="white")
        draw.text((W + 12, 5), f"FAST-LIO2 맵 (ROS 2), 위치 오차 평균 {100 * result['ate_rmse_m']:.1f}cm", font=font, fill="white")
        ff.stdin.write(np.asarray(image).tobytes())
    ff.stdin.close()
    ff.wait()
    print(out / "venue.mp4", round(node.walked, 1), "m")


if __name__ == "__main__":
    main()
