"""2D 운동학 시뮬레이터. 판단 로직만 확인한다. 발 미끄러짐이나 균형은 MuJoCo에서 본다.

  python3 -m k1_race.sim --races 20      콘 4개와 상대 로봇이 있는 10랩을 여러 번
  python3 -m k1_race.sim --panel         웹 패널 데모 (http://127.0.0.1:8080)
"""
import argparse
import math
import os
import random
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .core import RaceCore, Sensors, load_robot
from .planner import Obstacle
from .supervisor import Inputs
from .track import Track, build_centerline

DT = 0.05
ROBOT = Path(__file__).resolve().parent.parent / "config" / "robot.json"


def demo_track(v_max=1.0):
    t = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    pts = np.column_stack([16 * np.cos(t) + 1.5 * np.cos(2 * t), 8 * np.sin(t)])
    track = Track.new(build_centerline(pts), 2.0, 2.0)
    track.speed_sectors[0]["v_max"] = v_max
    track.overtake_sectors[0]["allow"] = True
    return track


class Sim:
    """K1 흉내. 명령을 늦게 따르고, 센서에는 잡음이 있다."""

    def __init__(self, core, seed=0, cones=(), rivals=()):
        self.core, self.rng = core, random.Random(seed)
        track = core.track or demo_track()
        self.x, self.y = track.to_xy(track.length - 1.0)
        self.yaw, self.v, self.vy, self.w = float(track.heading(track.length - 1.0)), 0.0, 0.0, 0.0
        self.world = track
        self.cones = [(*track.to_xy(s, d), r) for s, d, r in cones]
        self.rivals = [list(r) for r in rivals]  # [s, d, 속도]
        self.now, self.contacts, self._touching = 0.0, 0, False
        self.min_room, self.max_d = math.inf, 0.0
        self.mode, self.mode_at = "Velocity", 0.0
        self.tilt, self.shake = 0.0, 0.05
        self.faults = {}  # Inputs 항목을 덮어쓴다
        self.blind = False

    def fall(self):
        self.tilt = 1.5

    def obstacles(self):
        out = [Obstacle(x, y, 0, 0, r) for x, y, r in self.cones]
        for s, d, v, *going in self.rivals:
            v *= all(going)
            h = float(self.world.heading(s))
            out.append(Obstacle(*self.world.to_xy(s, d), v * math.cos(h), v * math.sin(h), 0.35))
        return out

    def step(self):
        self.now += DT
        rng = self.rng
        self.move_rivals()
        self.pose = (self.x + rng.gauss(0, .03), self.y + rng.gauss(0, .03), self.yaw + rng.gauss(0, .01))
        seen, age = self.sense()
        link = Inputs(odom_age=0, imu_age=0, operator_age=0, status_age=0, tilt=self.tilt, gyro=self.shake,
                      mode=self.mode, authority="API", rc_ok=True)
        for key, value in self.faults.items():
            setattr(link, key, value)
        out = self.core.tick(self.now, Sensors(
            *self.pose, self.v, self.w, seen, math.inf if self.blind else age, link))
        if out.mode_request and out.mode_request != self.mode:
            self.set_mode(out.mode_request)
        self.move(out, self.mode == "Velocity" and self.tilt < 1)
        self.score()
        return out

    def move_rivals(self):
        s, d = self.world.project((self.x, self.y))
        for rival in self.rivals:
            # 상대도 앞에 사람이 넘어져 있으면 선다. 뒤에서 밟고 지나가지는 않는다.
            gap = float(self.world.delta(s, rival[0]))
            rival[3:] = [not (0 < gap < 1.5 and abs(d - rival[1]) < 1.0)]
            rival[0] += rival[2] * DT * rival[3]

    def sense(self):
        """2D 시뮬에는 라이다가 없다. 정답 위치에 잡음을 섞어 준다."""
        rng = self.rng
        return [Obstacle(o.x + rng.gauss(0, .03), o.y + rng.gauss(0, .03), o.vx and o.vx + rng.gauss(0, .05),
                         o.vy and o.vy + rng.gauss(0, .05), o.r) for o in self.obstacles()
                if not math.hypot(o.x - self.x, o.y - self.y) >= 12], 0.0

    def set_mode(self, mode):
        self.mode, self.mode_at = mode, self.now

    def move(self, out, walking):
        if self.mode == "MimicGetUp" and self.now - self.mode_at > 4:
            self.mode, self.tilt = "Velocity", 0.0
        rng = self.rng
        self.v += ((out.vx if walking else 0) - self.v) * 0.2
        self.vy += ((out.vy if walking else 0) - self.vy) * 0.2
        # MuJoCo에서 잰 대로 회전은 명령의 절반만 따른다.
        self.w += ((0.5 * out.wz if walking else 0) - self.w) * 0.2
        self.yaw += (self.w + rng.gauss(0, .05)) * DT
        self.x += (self.v * math.cos(self.yaw) - self.vy * math.sin(self.yaw)) * DT
        self.y += (self.v * math.sin(self.yaw) + self.vy * math.cos(self.yaw)) * DT

    def score(self):
        truth, robot = self.obstacles(), self.core.robot
        room = min((math.hypot(o.x - self.x, o.y - self.y) - o.r - robot["body_radius"] for o in truth), default=9)
        if room < 0 and not self._touching:
            self.contacts += 1
        self._touching = room < 0
        self.min_room = min(self.min_room, room)
        self.max_d = max(self.max_d, abs(self.world.project((self.x, self.y))[1]))


def race(seed, laps=10):
    """콘 4개와 느린 상대 1대. 한 번 넘어진다."""
    rng = random.Random(seed)
    robot = dict(load_robot(ROBOT), race_laps=laps)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "track.json"
        track = demo_track(robot["verified_vmax"])
        track.save(path)
        core = RaceCore(path, robot, tmp)
        # 콘끼리는 떨어뜨리고, 가운데 놓여도 지나갈 폭이 남는 위치만 쓴다.
        gap = track.length / 4
        cones = [(8 + k * gap + rng.uniform(0, gap / 2), rng.uniform(-0.8, 0.8), 0.2) for k in range(4)]
        sim = Sim(core, seed, cones, [[6.0, rng.choice([-1.6, 1.6]), rng.uniform(0.4, 0.6)]])
        sim.step()
        core.start()
        fall_at = rng.uniform(30, 200)
        while sim.now < 1800:
            if sim.now >= fall_at:
                sim.fall()
                fall_at = math.inf
            if sim.step().state == "SAFE_STOP":
                break
        core.close()
        return {"seed": seed, "laps": core.laps.laps, "time": round(sim.now, 1), "contacts": sim.contacts,
                "min_room": round(sim.min_room, 2), "max_d": round(sim.max_d, 2), "end": core.supervisor.reason}


def run_panel(sim_class, track_path, port):
    """시뮬레이터를 실제 시간으로 돌리며 웹 패널로 조종한다. 이 PC에서만 열린다."""
    from .panel import serve
    path = Path(track_path)
    if not path.exists():
        demo_track().save(path)
    core = RaceCore(path, load_robot(ROBOT), path.parent)
    L = core.track.length
    sim = sim_class(core, 0, [(L * .2, .3, .2), (L * .45, -.4, .2), (L * .7, .2, .2)], [[6.0, 1.6, 0.4]])
    serve(core, "127.0.0.1", port, os.environ.get("K1_PANEL_PASSWORD", "demo"))
    print(f"http://127.0.0.1:{port}  아이디는 아무거나, 비밀번호는 K1_PANEL_PASSWORD(기본 demo)", flush=True)
    while True:
        begin = time.monotonic()
        sim.step()
        time.sleep(max(0, DT - (time.monotonic() - begin)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--races", type=int, default=0)
    ap.add_argument("--laps", type=int, default=10)
    ap.add_argument("--panel", action="store_true")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--track", default="runs/demo/track.json")
    args = ap.parse_args()
    if args.races:
        with ProcessPoolExecutor(max(1, (os.cpu_count() or 4) - 3)) as pool:
            rows = list(pool.map(race, range(args.races), [args.laps] * args.races))
        for row in rows:
            print(row)
        good = [r for r in rows if r["laps"] >= args.laps and r["contacts"] == 0 and r["max_d"] <= 2.0]
        print(f"무접촉, 트랙 안 {args.laps}랩 완주 {len(good)}/{len(rows)}")
    if args.panel:
        run_panel(Sim, args.track, args.port)


if __name__ == "__main__":
    main()
