"""로봇 17대가 함께 달리는 경주. 콘은 트랙 양쪽 경계를 표시한다.

  .venv/bin/python -m k1_race.field --races 12
  .venv/bin/python -m k1_race.field --video runs/field.mp4

우리 K1만 관절 물리로 걷는다. 상대 16대는 규칙대로 움직이는 몸체다(앞차 따라가기, 빈 옆으로 추월, 가끔 넘어짐).
상대의 속도, 넘어지는 빈도, 출발 배치, 트랙 모양과 콘 간격은 모두 가정이다.
"""
import argparse
import os
import random
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


from . import kros
from .bench import grass
from .core import RaceCore, load_robot
from .mujoco_sim import MujocoSim, video
from .pack import LANES, ROW, SPEED, Pack
from .sim import DT, demo_track

ROOT = Path(__file__).resolve().parent.parent
POLICY, ROBOT = str(ROOT / "policies" / "k1_race_grass_v1"), ROOT / "config" / "robot_trained.json"
TOTAL = 17
VMAX = 2.85  # 우리 최고 속도 설정 [m/s]. 푹신한 땅에서 실제로는 3.0까지 나간다. 3.0으로 두면 가끔 넘어진다
CONE_EVERY, CONE_AT = 2.0, 2.2       # 콘 간격과 중심선에서의 거리 [m]
SHY = 0.2                            # 콘 안쪽으로 더 비워 두는 폭. 몸이 좌우로 이만큼 흔들린다 [m]


def boundary(track):
    n = round(track.length / CONE_EVERY)
    return [(k * track.length / n, side * CONE_AT, 0.2) for k in range(n) for side in (1, -1)]


class FieldSim(MujocoSim):
    def __init__(self, core, seed, row, total=TOTAL, speed=SPEED, fall_rate=0.003, cones=None,
                 **kw):
        track = core.track
        ours = track.length - 1.0
        slots = [(ours + (row - k // 3) * ROW, LANES[k % 3]) for k in range(total)]
        slots.remove((ours, 0.0))
        self.pack = Pack(track, slots, random.Random(seed + 1000), speed, fall_rate)
        super().__init__(core, seed, cones or boundary(track), [[s, d, 0.0] for s, d in slots], **kw)
        self.progress, self._last = ours, ours
        self.worst = self.place

    @property
    def place(self):
        return 1 + int((self.pack.s > self.progress).sum())

    def move_rivals(self):
        s, d = self.world.project((self.x, self.y))
        self.progress += float(self.world.delta(s, self._last))
        self._last = s
        if self.core.supervisor.state == "READY":
            return
        self.pack.step(DT, s, d, self.v)
        self.rivals[:] = [[a, b, c] for a, b, c in zip(self.pack.s, self.pack.d, self.pack.v)]
        self.worst = max(self.worst, self.place)

    def rival_down(self, i):
        return self.pack.down[i] > 0


def setup(seed, laps, tmp, vmax=VMAX, row=None, robot=ROBOT, policy=POLICY, rough=0.04, friction=0.4, map="demo",
          soft=None, **kw):
    """map='kros'는 실제 대회 경기장이다. soft: 땅의 강성, 0이면 단단하다."""
    robot = dict(load_robot(robot), race_laps=laps, verified_vmax=vmax)
    path = Path(tmp) / "track.json"
    real = map == "kros"
    track = (kros.track if real else demo_track)(vmax)
    if real:
        kw.update(cones=kros.cones(track), area=kros.AREA)
    track.width_left -= SHY
    track.width_right -= SHY
    track.save(path)
    row = random.Random(seed).randrange(6) if row is None else row
    sim = FieldSim(RaceCore(path, robot, tmp), seed, row, policy=policy, rough=rough, friction=friction,
                   terrain_seed=seed, **kw)
    soft = (kros.SOFT if real else 0) if soft is None else soft
    if soft:
        grass(sim.k1, soft, 0, seed)
    if kw.get("film"):  # 영상에서는 잔디밭처럼 보이게
        floor = sim.k1.model.geom("floor")
        floor.matid[0], floor.rgba[:] = -1, [.33, .47, .22, 1]
    return sim


def race(job):
    seed, laps, vmax, kw = job
    with tempfile.TemporaryDirectory() as tmp:
        sim = setup(seed, laps, tmp, vmax, **kw)
        core = sim.core
        start = sim.place
        sim.step()
        core.start()
        falls, down, modes = 0, False, {}
        while sim.now < 180 * laps:
            out = sim.step()
            falls += out.state == "FALLEN" and not down
            down = out.state in ("FALLEN", "GETUP")
            modes[core.plan.mode] = modes.get(core.plan.mode, 0) + 1
            if out.state == "SAFE_STOP":
                break
        core.close()
        n = sum(modes.values())
        return {"seed": seed, "laps": core.laps.laps, "start": start, "worst": sim.worst, "finish": sim.place,
                "time": round(sim.now, 1), "contacts": sim.contacts, "falls": falls, "max_d": round(sim.max_d, 2),
                "rival_falls": sim.pack.falls, "end": core.supervisor.reason,
                "modes": {k: round(v / n, 2) for k, v in modes.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--races", type=int, default=0)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--laps", type=int, default=1)
    ap.add_argument("--vmax", type=float, default=VMAX)
    ap.add_argument("--total", type=int, default=TOTAL)
    ap.add_argument("--row", type=int, help="출발 줄(0이 맨 앞). 비우면 무작위")
    ap.add_argument("--speed", type=float, nargs=2, default=SPEED, help="상대의 속도 범위 [m/s]")
    ap.add_argument("--rough", type=float, default=0.04)
    ap.add_argument("--friction", type=float, default=0.4)
    ap.add_argument("--map", choices=("demo", "kros"), default="kros" if kros.DATA.exists() else "demo",
                    help="kros: 실제 대회 경기장(좌표 파일이 있으면 기본). demo: 시험용 타원")
    ap.add_argument("--soft", type=float, help="땅의 강성. 작을수록 푹 꺼진다. 0이면 단단하다")
    ap.add_argument("--video")
    ap.add_argument("--seconds", type=float, default=150, help="영상 길이")
    args = ap.parse_args()
    kw = {k: getattr(args, k) for k in ("total", "row", "speed", "rough", "friction", "map", "soft")}
    if args.races:
        jobs = [(args.first_seed + k, args.laps, args.vmax, kw) for k in range(args.races)]
        with ProcessPoolExecutor(max(1, (os.cpu_count() or 4) - 3)) as pool:
            rows = list(pool.map(race, jobs))
        for row in rows:
            print(row)
        done = [r for r in rows if r["laps"] >= args.laps]
        print(f"{args.total}대 경주 {args.laps}랩: 완주 {len(done)}/{len(rows)}, "
              f"무접촉 {sum(r['contacts'] == 0 for r in rows)}, 무전도 {sum(r['falls'] == 0 for r in rows)}, "
              f"1등 {sum(r['finish'] == 1 for r in done)}, 트랙 안 {sum(r['max_d'] <= 2 for r in rows)}")
    if args.video:
        video(args.video, args.first_seed, args.vmax, make=setup, seconds=args.seconds, **kw)


if __name__ == "__main__":
    main()
