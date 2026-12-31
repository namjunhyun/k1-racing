"""정책 비교 시험. 같은 땅, 같은 명령, 같은 시드로 걷게 해 버틴 비율과 속도 오차를 잰다.

  .venv/bin/python -m k1_race.bench walk_natural runs/policies/1000 --seeds 10
  .venv/bin/python -m k1_race.bench policies/k1_race_v1 --grass --seeds 24     꺼지는 땅과 숨은 구덩이
"""
import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco
import numpy as np

from .mujoco_k1 import K1

# 이름: (높낮이[m], 마찰, 속도[m/s])
CASES = {"평지 1.0": (0, None, 1.0), "평지 1.5": (0, None, 1.5), "평지 2.0": (0, None, 2.0), "평지 2.5": (0, None, 2.5),
         "요철6cm 1.0": (0.06, None, 1.0), "요철10cm 1.0": (0.10, None, 1.0), "요철6cm 2.5": (0.06, None, 2.5),
         "마찰0.1 1.0": (0, 0.1, 1.0), "6cm+마찰0.2 1.0": (0.06, 0.2, 1.0), "6cm+마찰0.2 1.5": (0.06, 0.2, 1.5),
         "6cm+마찰0.2 2.5": (0.06, 0.2, 2.5)}
# 이름: (높낮이, 마찰, 속도, 땅의 강성[1/s^2], 구덩이 깊이[m]). 강성 150은 걸을 때 2~3cm, 80은 4cm, 40은 7cm쯤 꺼진다
GRASS = {"평지 2.5": (0, None, 2.5, 0, 0), "평지 3.0": (0, None, 3.0, 0, 0),
         "구덩이8cm 2.0": (0.04, 0.6, 2.0, 0, 0.08), "구덩이12cm 2.0": (0.04, 0.6, 2.0, 0, 0.12),
         "꺼짐2cm 2.0": (0.04, 0.4, 2.0, 150, 0), "꺼짐4cm 1.5": (0.04, 0.4, 1.5, 80, 0),
         "꺼짐4cm 2.0": (0.04, 0.4, 2.0, 80, 0), "꺼짐7cm 1.0": (0.04, 0.4, 1.0, 40, 0),
         "꺼짐7cm 1.5": (0.04, 0.4, 1.5, 40, 0)}
# 모터 최고 회전 속도 [rad/s]: QC080(다리, 허리) 110rpm, QC060(발목 롤, 팔) 200rpm
MOTOR = {True: 11.52, False: 20.94}


def grass(k1, soft, hole, seed):
    """땅을 스프링처럼 꺼지게 하거나 숨은 구덩이를 판다."""
    m = k1.model
    floor = m.geom("floor").id
    if soft:
        m.geom_priority[floor] = 1
        m.geom_solref[floor], m.geom_solimp[floor] = [-soft, -1.4 * math.sqrt(soft)], [.9, .9, .001, .5, 2]
    if hole:
        rows, cols, (sx, sy, sz, _) = int(m.hfield_nrow[0]), int(m.hfield_ncol[0]), m.hfield_size[0]
        z = m.hfield_data.reshape(rows, cols) * sz
        x, y = np.meshgrid(np.linspace(-sx, sx, cols), np.linspace(-sy, sy, rows))
        rng = np.random.default_rng(seed + 50)
        for _ in range(int(2 * sx * sy)):  # 1제곱미터에 0.5개, 폭 30~50cm
            a, b, radius = rng.uniform(-sx, sx), rng.uniform(-sy, sy), rng.uniform(.15, .25)
            if math.dist((a, b), k1.data.qpos[:2]) > 1:
                i, j = round((b + sy) / (2 * sy) * (rows - 1)), round((a + sx) / (2 * sx) * (cols - 1))
                w = slice(max(0, i - 6), i + 7), slice(max(0, j - 6), j + 7)
                z[w] -= hole * np.clip((radius + .05 - np.hypot(x[w] - a, y[w] - b)) / .05, 0, 1)
        z = np.maximum(z, -hole - sz)
        low, k1.model.hfield_size[0, 2] = z.min(), np.ptp(z)
        m.hfield_data[:] = ((z - low) / np.ptp(z)).ravel()
        m.geom_pos[floor, 2] += low
        k1.data.qpos[2] += 0.02
        mujoco.mj_forward(m, k1.data)


def walk(job):
    """12초 걷는다. 앞 2초는 출발이므로 속도에서 뺀다. (끝까지 걸었는가, 평균 전진 속도, 모터 한계를 넘은 시간 비율)"""
    policy, (rough, friction, speed, *ground), seed = job
    rng = np.random.default_rng(seed)
    k1 = K1((), policy=policy, rough=rough, friction=friction, seed=seed,
            pose=(rng.uniform(-12, -8), rng.uniform(-8, 8), 0))
    if ground:
        grass(k1, *ground, seed)
    k1.policy.high[0] = max(k1.policy.high[0], speed)  # 배운 범위 밖의 속도도 시험한다
    speeds, over = [], []
    top = np.array([MOTOR[bool(q > 90)] for q in k1.limit])
    k1.on_physics = lambda: over.append(bool((np.abs(k1.data.qvel[k1.vadr]) > top).any()))
    for i in range(600):
        turn = 1.5 * math.atan2(math.sin(-k1.yaw), math.cos(-k1.yaw))
        k1.step((min(speed, 0.03 * i), 0, turn))
        if k1.tilt > 1.0:
            return False, 0.0, float(np.mean(over))
        if i > 100:
            speeds.append(k1.velocity[0])
    # 넘어지지 않으려고 서 버리는 정책도 실패다.
    return np.mean(speeds) > 0.6 * speed, float(np.mean(speeds)), float(np.mean(over))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policies", nargs="+")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--grass", action="store_true")
    ap.add_argument("--case", nargs="+", help="이 이름이 들어간 조건만")
    args = ap.parse_args()
    cases = {k: v for k, v in (GRASS if args.grass else CASES).items() if not args.case or any(c in k for c in args.case)}
    names = [str(Path(p).resolve()) if Path(p).exists() else p for p in args.policies]
    jobs = [(p, case, s) for case in cases.values() for p in names for s in range(args.first_seed, args.first_seed + args.seeds)]
    with ProcessPoolExecutor(args.workers) as pool:
        got = np.array(list(pool.map(walk, jobs, chunksize=2))).reshape(len(cases), len(names), args.seeds, 3)
    print("조건 | " + " | ".join(Path(p).name for p in names) + "   (끝까지 걸은 횟수, 그때 평균 속도, 모터 한계 넘은 시간)")
    for name, row in zip(cases, got):
        cells = []
        for runs in row:
            up = runs[:, 0] > 0
            cells.append(f"{int(up.sum()):2d}/{len(up)} {runs[up, 1].mean() if up.any() else float('nan'):.2f}m/s {100 * runs[:, 2].mean():.1f}%")
        print(name, "|", " | ".join(cells))


if __name__ == "__main__":
    main()
