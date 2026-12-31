"""MuJoCo K1으로 레이스 코어를 폐루프로 시험한다.

  .venv/bin/python -m k1_race.mujoco_sim --races 12 --laps 2
  .venv/bin/python -m k1_race.mujoco_sim --video runs/race.mp4
  .venv/bin/python -m k1_race.mujoco_sim --panel

콘과 상대의 위치는 로봇에 단 라이다(VLP-32C) 점구름에서 찾는다. 자기 위치는 아직 정답에 잡음을 섞어 준다.
넘어지면 공식 기립 정책으로 일어나 이어서 달린다. --fall은 경주마다 한 번 세게 밀어 넘어뜨린다.
"""
import argparse
import math
import os
import random
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .core import RaceCore, load_robot
from .lidar import Tracker, detect
from .mujoco_k1 import K1, PAYLOAD_KG
from .sim import ROBOT, Sim, demo_track, run_panel


class MujocoSim(Sim):
    def __init__(self, core, seed=0, cones=(), rivals=(), terrain_seed=0, **kw):
        super().__init__(core, seed, cones, rivals)
        self.k1 = K1(self.cones, len(self.rivals), pose=(self.x, self.y, self.yaw), seed=terrain_seed, **kw)
        self.body_t = 0.0
        self.on_policy_step, self.push = None, (0, 0, 0)
        self.lidar_rng, self.tracker = np.random.default_rng(seed), Tracker()
        self.scan_at, self.seen = -math.inf, []
        self.cloud = self.solid = np.zeros((0, 3))

    def sense(self):
        """10Hz로 돌며 콘과 상대를 찾는다. 정답 위치는 쓰지 않는다."""
        if self.now - self.scan_at > 0.1 - 1e-6:
            self.scan_at = self.now
            k1 = self.k1
            head = k1.data.body("payload")
            # 추정한 위치와 방향으로 옮긴다. 기울기는 IMU에서 온다고 보고 잡음을 넣는다.
            x, y, yaw = self.pose
            err = self.lidar_rng.normal(0, 0.005, 2)
            turn = yaw - self.yaw
            rot = np.array([[math.cos(turn), -math.sin(turn), err[1]], [math.sin(turn), math.cos(turn), -err[0]],
                            [-err[1], err[0], 1]]) @ head.xmat.reshape(3, 3)
            at = head.xpos + [x - self.x, y - self.y, 0]
            self.cloud = k1.scan(self.lidar_rng) @ rot.T + at
            found, self.solid = detect(self.cloud, at[:2])
            self.seen = self.tracker.update(self.now, found, at[:2])
        return self.seen, self.now - self.scan_at

    def fall(self):
        """옆이나 앞뒤에서 0.5초 동안 세게 민다."""
        a, force = self.rng.uniform(-math.pi, math.pi), self.rng.uniform(400, 560)
        self.push = (self.now + 0.5, force * math.cos(a), force * math.sin(a))

    def rival_down(self, i):
        return False

    def set_mode(self, mode):
        self.k1.set_mode(mode)  # 옆으로 누워 기립을 거부하면 모드가 그대로 남는다
        self.mode = self.k1.mode

    def move(self, out, walking):
        k1 = self.k1
        until, fx, fy = self.push
        k1.data.xfrc_applied[k1.pelvis, :3] = k1.rot @ [fx, fy, 0] if self.now < until else 0
        for i, rival in enumerate(self.rivals):
            k1.move_rival(i, *self.world.to_xy(rival[0], rival[1]), float(self.world.heading(rival[0])),
                          self.rival_down(i))
        cmd = (out.vx, out.vy, out.wz) if walking else (0, 0, 0)
        hit = False
        while self.body_t < self.now - 1e-9:
            k1.step(cmd)
            hit |= k1.touched
            self.body_t += k1.policy.dt
            if self.on_policy_step:
                self.on_policy_step()
        self.x, self.y = k1.data.qpos[:2]
        self.yaw, self.tilt = k1.yaw, k1.tilt
        self.v, self.vy = k1.velocity
        self.w = float(k1.gyro[2])
        self.mode, self.shake = k1.mode, float(np.linalg.norm(k1.gyro))
        self.hit = hit

    def score(self):
        """접촉은 어림한 원이 아니라 실제 충돌로 센다."""
        if self.hit and not self._touching:
            self.contacts += 1
        self._touching = self.hit
        self.max_d = max(self.max_d, abs(self.world.project((self.x, self.y))[1]))


def setup(seed, laps, tmp, vmax=None, terrain_seed=0, robot=ROBOT, **kw):
    rng = random.Random(seed)
    robot = dict(load_robot(robot), race_laps=laps)
    if vmax:
        robot["verified_vmax"] = vmax
    path = Path(tmp) / "track.json"
    track = demo_track(robot["verified_vmax"])
    track.save(path)
    core = RaceCore(path, robot, tmp)
    gap = track.length / 4
    cones = [(8 + k * gap + rng.uniform(0, gap / 2), rng.uniform(-0.8, 0.8), 0.2) for k in range(4)]
    return MujocoSim(core, seed, cones, [[6.0, rng.choice([-1.6, 1.6]), rng.uniform(0.4, 0.6)]],
                     terrain_seed=terrain_seed, **kw)


def race(job):
    seed, laps, vmax, payload, friction, rough, fall, policy, robot = job
    with tempfile.TemporaryDirectory() as tmp:
        sim = setup(seed, laps, tmp, vmax, payload=payload, friction=friction, rough=rough, terrain_seed=seed,
                    policy=policy, robot=robot)
        core = sim.core
        sim.step()
        core.start()
        fall_at = sim.rng.uniform(15, 50) if fall else math.inf
        falls, down = 0, False
        while sim.now < 180 * laps:
            if sim.now >= fall_at:
                sim.fall()
                fall_at = math.inf
            out = sim.step()
            falls += out.state == "FALLEN" and not down
            down = out.state in ("FALLEN", "GETUP")
            if out.state == "SAFE_STOP":
                break
        core.close()
        return {"seed": seed, "laps": core.laps.laps, "time": round(sim.now, 1), "contacts": sim.contacts,
                "falls": falls, "max_d": round(sim.max_d, 2), "end": core.supervisor.reason,
                "lap_times": [round(t, 1) for t in core.laps.times]}


def mujoco_png(path, pixels):
    import subprocess
    h, w, _ = pixels.shape
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                    "-i", "-", str(path)], input=pixels.tobytes(), check=True)


def radar(sim, size=300, reach=8.0):
    """라이다로 본 것만 위에서 그린다. 위쪽이 로봇 앞이다."""
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (size, size), (12, 16, 24))
    pen = ImageDraw.Draw(img)
    c, s = math.cos(sim.yaw), math.sin(sim.yaw)
    scale = size / 2 / reach

    def at(xy):
        d = np.atleast_2d(np.asarray(xy, float)[..., :2]) - (sim.x, sim.y)
        return np.column_stack([size / 2 + (s * d[:, 0] - c * d[:, 1]) * scale,
                                size / 2 - (c * d[:, 0] + s * d[:, 1]) * scale])
    pen.point([tuple(q) for q in at(sim.cloud[::3])], (60, 110, 150))
    pen.point([tuple(q) for q in at(sim.solid)], (255, 255, 255))
    for o in sim.seen:
        x, y = at((o.x, o.y))[0]
        color = (90, 160, 255) if o.r > 0.3 else (255, 140, 30)
        pen.ellipse([x - o.r * scale, y - o.r * scale, x + o.r * scale, y + o.r * scale], outline=color, width=2)
        pen.text((x + 9, y - 6), f"ROBOT {o.speed:.1f}m/s" if o.r > 0.3 else "CONE", color)
    plan = sim.core.plan
    if plan and plan.path:
        pen.line([tuple(q) for q in at(plan.path)], (80, 255, 110), 3)
        pen.text((8, size - 18), f"MPC {plan.mode} {sim.v:.1f}m/s", (80, 255, 110))
    x, y = size / 2, size / 2
    pen.polygon([(x, y - 7), (x - 5, y + 5), (x + 5, y + 5)], (255, 255, 255))
    pen.text((8, 6), "VLP-32C", (200, 210, 220))
    pen.rectangle([0, 0, size - 1, size - 1], outline=(120, 130, 140))
    return np.asarray(img)


def video(path, seed, vmax, make=None, seconds=150, **kw):
    """한 바퀴를 따라가며 찍는다. 같은 이름의 .json(주행 기록)과 .png(위에서 본 사진)도 남긴다."""
    import json
    import subprocess

    import mujoco
    with tempfile.TemporaryDirectory() as tmp:
        sim = (make or setup)(seed, 1, tmp, vmax, film=True, **kw)
        w, h = 960, 540
        sim.k1.model.vis.global_.offwidth, sim.k1.model.vis.global_.offheight = w, h
        renderer = mujoco.Renderer(sim.k1.model, h, w, max_geom=9000)
        cam = mujoco.MjvCamera()
        cam.distance, cam.elevation = 5.5, -22
        cam.azimuth = math.degrees(sim.yaw)
        options = mujoco.MjvOption()
        options.geomgroup[3] = 0  # 충돌용 형상은 숨긴다
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        ff = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "25",
             "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", str(path)], stdin=subprocess.PIPE)
        count, trace, events = [0], [], []
        track = sim.world
        around = track.points.min(0), track.points.max(0)
        arc = [k * track.length / 156 for k in range(157)]
        edges = [[track.to_xy(q, d) for q in arc] for d in (track.width_left, -track.width_right)]
        eye = np.eye(3).ravel()

        def mark(scene, kind, size, pos, rgba, ends=None):
            if scene.ngeom < scene.maxgeom:
                geom = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(geom, kind, size, pos, eye, rgba)
                if ends:
                    mujoco.mjv_connector(geom, kind, .04, *ends)
                scene.ngeom += 1

        def paint(scene, reach):
            """트랙 경계와 지금 고른 경로를 바닥에 그린다."""
            for line in edges:
                for a, b in zip(line, line[1:]):
                    if math.dist(a, sim.k1.data.qpos[:2]) < reach:
                        mark(scene, mujoco.mjtGeom.mjGEOM_CAPSULE, [.04, 0, 0], [0, 0, 0], [1, 1, 1, 1],
                             ([*a, .02], [*b, .02]))
            for x, y in sim.core.plan.path if sim.core.plan else []:
                mark(scene, mujoco.mjtGeom.mjGEOM_SPHERE, [.05, 0, 0], [x, y, .03], [.3, 1, .4, 1])
            near = sim.cloud[np.hypot(*(sim.cloud[:, :2] - (sim.x, sim.y)).T) < 9]
            for q in near[::max(1, len(near) // 2500)]:
                mark(scene, mujoco.mjtGeom.mjGEOM_SPHERE, [.012, 0, 0], q, [.2, .8, 1, 1])
            for q in sim.solid[::max(1, len(sim.solid) // 800)]:
                mark(scene, mujoco.mjtGeom.mjGEOM_SPHERE, [.018, 0, 0], q, [1, .15, .15, 1])

        def draw():
            count[0] += 1
            if count[0] % 2:
                return
            cam.lookat[:] = [sim.k1.data.qpos[0], sim.k1.data.qpos[1], 0.7]
            turn = (math.degrees(sim.k1.yaw) - cam.azimuth + 180) % 360 - 180
            cam.azimuth += 0.03 * turn
            renderer.update_scene(sim.k1.data, cam, options)
            paint(renderer.scene, 25)
            frame = renderer.render().copy()
            inset = radar(sim)
            frame[10:10 + len(inset), w - 10 - len(inset):w - 10] = inset
            ff.stdin.write(frame.tobytes())
        sim.on_policy_step = draw
        sim.step()
        sim.core.start()
        top = mujoco.MjvCamera()
        top.lookat[:], top.distance, top.elevation, top.azimuth = [*np.mean(around, 0), 0], 1.1 * max(24, *np.ptp(around, 0)), -58, \
            90 if np.ptp(around, 0)[0] >= np.ptp(around, 0)[1] else 0  # 긴 쪽을 가로로
        while sim.now < seconds and sim.step().state != "SAFE_STOP" and sim.tilt < 1:
            plan = sim.core.plan
            if len(trace) <= sim.now * 5:
                rival = sim.world.to_xy(*sim.rivals[0][:2])
                trace.append([round(float(q), 2) for q in (sim.now, sim.x, sim.y, sim.v, *rival)])
            if not events or events[-1][1] != plan.mode:
                events.append([round(sim.now, 2), plan.mode])
            if abs(sim.now - 12) < 0.026 and not Path(path).with_suffix(".png").exists():
                renderer.update_scene(sim.k1.data, top, options)
                paint(renderer.scene, 99)
                mujoco_png(Path(path).with_suffix(".png"), renderer.render())
        Path(path).with_suffix(".json").write_text(json.dumps(
            {"trace": trace, "events": events, "cones": [[round(float(q), 2) for q in c] for c in sim.cones],
             "edges": [[[round(float(q), 2) for q in p] for p in line] for line in edges]}))
        ff.stdin.close()
        ff.wait()
        sim.core.close()
        print(path, "끝:", sim.core.supervisor.reason, "접촉", sim.contacts, "시간", round(sim.now, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--races", type=int, default=0)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--laps", type=int, default=2)
    ap.add_argument("--vmax", type=float)
    ap.add_argument("--payload", type=float, default=PAYLOAD_KG)
    ap.add_argument("--friction", type=float)
    ap.add_argument("--rough", type=float, default=0.0, help="땅의 높낮이 차이 [m]")
    ap.add_argument("--fall", action="store_true", help="경주마다 한 번 넘어뜨린다")
    ap.add_argument("--policy", default="walk_natural", type=lambda p: str(Path(p).resolve()) if Path(p).exists() else p)
    ap.add_argument("--robot", default=ROBOT, help="정책에 맞는 회전 설정")
    ap.add_argument("--video")
    ap.add_argument("--panel", action="store_true")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--track", default="runs/demo/track.json")
    args = ap.parse_args()
    if args.races:
        jobs = [(args.first_seed + k, args.laps, args.vmax, args.payload, args.friction, args.rough, args.fall,
                 args.policy, args.robot)
                for k in range(args.races)]
        with ProcessPoolExecutor(max(1, (os.cpu_count() or 4) - 3)) as pool:
            rows = list(pool.map(race, jobs))
        for row in rows:
            print(row)
        good = [r for r in rows if r["laps"] >= args.laps and r["contacts"] == 0 and r["max_d"] <= 2.0
                and (args.fall or r["falls"] == 0)]
        print(f"MuJoCo 무접촉, {'넘어뜨림,' if args.fall else '무전도,'} 트랙 안 {args.laps}랩 완주 {len(good)}/{len(rows)}")
    if args.video:
        video(args.video, args.first_seed, args.vmax, policy=args.policy, robot=args.robot, rough=args.rough,
              friction=args.friction)
    if args.panel:
        run_panel(MujocoSim, args.track, args.port)


if __name__ == "__main__":
    main()
