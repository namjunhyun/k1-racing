"""학습 전후 비교 영상. 여러 정책을 같은 땅에서 같은 명령으로 걷게 해 나란히 보여 준다.

  .venv/bin/python -m k1_race.clip runs/learn.mp4 공식=walk_natural 1000회=runs/policies/1000 3000회=runs/policies/3000
  옵션: --speed 1.0 --rough 0.06 --friction 0.2 --seconds 12
  화면마다 땅을 따로 정하려면 이름=정책@높낮이,마찰,땅의 강성,구덩이 깊이   예: "구덩이 8cm=policies/k1_race_v1@0.04,0.6,0,0.08"
"""
import argparse
import math
import subprocess
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .bench import grass
from .mujoco_k1 import K1

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"
W, H = 640, 480


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path)
    ap.add_argument("policies", nargs="+")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--rough", type=float, default=0.06)
    ap.add_argument("--friction", type=float, default=0.2)
    ap.add_argument("--seconds", type=float, default=12)
    ap.add_argument("--green", action="store_true", help="바닥을 풀색으로")
    ap.add_argument("--columns", type=int)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    runs = []
    for item in args.policies:
        name, _, policy = item.partition("=")
        policy, _, ground = policy.partition("@")
        rough, friction, soft, hole = map(float, ground.split(",")) if ground else (args.rough, args.friction, 0, 0)
        policy = str(Path(policy).resolve()) if Path(policy).exists() else policy
        k1 = K1((), policy=policy, rough=rough, friction=friction, seed=args.seed, pose=(-8, 0, 0))
        if soft or hole:
            grass(k1, soft, hole, args.seed)
        if args.green:
            floor = k1.model.geom("floor")
            floor.matid[0], floor.rgba[:] = -1, [.33, .47, .22, 1]
        k1.policy.high[0] = max(k1.policy.high[0], args.speed)
        k1.model.vis.global_.offwidth, k1.model.vis.global_.offheight = W, H
        cam = mujoco.MjvCamera()
        cam.distance, cam.elevation, cam.azimuth = 3.6, -12, 110
        runs.append([name, k1, mujoco.Renderer(k1.model, H, W), cam, None])
    columns = args.columns or len(runs)
    rows = math.ceil(len(runs) / columns)
    options = mujoco.MjvOption()
    options.geomgroup[3] = 0
    big, small = ImageFont.truetype(FONT, 26, index=1), ImageFont.truetype(FONT, 18, index=1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                           f"{W * columns}x{H * rows}", "-r", "25", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                           "-crf", "22", str(args.out)], stdin=subprocess.PIPE)
    for i in range(round(args.seconds * 50)):
        t = i / 50
        tiles = []
        for run in runs:
            name, k1, renderer, cam, fell = run
            turn = 1.5 * math.atan2(math.sin(-k1.yaw), math.cos(-k1.yaw))  # 앞을 보고 곧게 걷게 한다
            # 멈춘 상태에서 2m/s 이상을 갑자기 주면 두 정책 모두 출발하지 않는다. 1.5m/s^2로 올린다.
            k1.step((min(args.speed, 1.5 * t), 0, turn) if fell is None else (0, 0, 0))
            if fell is None and k1.tilt > 1.0:
                run[4] = fell = t
                k1.set_mode("Damping")
            if i % 2:
                continue
            x = float(k1.data.qpos[0])
            cam.lookat[:] = [x, k1.data.qpos[1], 0.6]
            renderer.update_scene(k1.data, cam, options)
            image = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(image)
            draw.rectangle([0, 0, W, 66], fill=(16, 20, 28))
            draw.text((12, 6), name, font=big, fill="white")
            state = f"{x + 8:4.1f}m 걸음" + (f", {fell:.1f}초에 넘어짐" if fell is not None else "")
            draw.text((12, 40), state, font=small, fill=(255, 120, 110) if fell is not None else (150, 230, 170))
            tiles.append(np.asarray(image))
        if tiles:
            ff.stdin.write(np.concatenate([np.concatenate(tiles[k:k + columns], 1)
                                           for k in range(0, len(tiles), columns)]).tobytes())
    ff.stdin.close()
    ff.wait()
    for name, k1, *_, fell in runs:
        print(name, f"{k1.data.qpos[0] + 8:.1f}m", "넘어짐" if fell is not None else "서 있음")


if __name__ == "__main__":
    main()
