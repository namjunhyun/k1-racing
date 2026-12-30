"""정책 비교 시험. 같은 땅, 같은 명령, 같은 시드로 걷게 해 버틴 비율과 속도 오차를 잰다.

  .venv/bin/python -m k1_race.bench walk_natural runs/policies/1000 --seeds 10
"""
import argparse
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .mujoco_k1 import K1

# 이름: (높낮이[m], 마찰, 속도[m/s])
CASES = {"평지 1.0": (0, None, 1.0), "평지 1.5": (0, None, 1.5), "평지 2.0": (0, None, 2.0), "평지 2.5": (0, None, 2.5),
         "요철6cm 1.0": (0.06, None, 1.0), "요철10cm 1.0": (0.10, None, 1.0), "요철6cm 2.5": (0.06, None, 2.5),
         "마찰0.1 1.0": (0, 0.1, 1.0), "6cm+마찰0.2 1.0": (0.06, 0.2, 1.0), "6cm+마찰0.2 1.5": (0.06, 0.2, 1.5),
         "6cm+마찰0.2 2.5": (0.06, 0.2, 2.5)}
# 모터 최고 회전 속도 [rad/s]: QC080(다리, 허리) 110rpm, QC060(발목 롤, 팔) 200rpm
MOTOR = {True: 11.52, False: 20.94}


def walk(job):
    """12초 걷는다. 앞 2초는 출발이므로 속도에서 뺀다. (버텼는가, 평균 전진 속도, 모터 한계를 넘은 시간 비율)"""
    policy, (rough, friction, speed), seed = job
    rng = np.random.default_rng(seed)
    k1 = K1((), policy=policy, rough=rough, friction=friction, seed=seed,
            pose=(rng.uniform(-12, -8), rng.uniform(-8, 8), 0))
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
    return True, float(np.mean(speeds)), float(np.mean(over))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policies", nargs="+")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    names = [str(Path(p).resolve()) if Path(p).exists() else p for p in args.policies]
    jobs = [(p, case, s) for case in CASES.values() for p in names for s in range(args.seeds)]
    with ProcessPoolExecutor(args.workers) as pool:
        got = np.array(list(pool.map(walk, jobs, chunksize=2))).reshape(len(CASES), len(names), args.seeds, 3)
    print("조건 | " + " | ".join(Path(p).name for p in names) + "   (버틴 횟수, 버텼을 때 평균 속도, 모터 한계 넘은 시간)")
    for name, row in zip(CASES, got):
        cells = []
        for runs in row:
            up = runs[:, 0] > 0
            cells.append(f"{int(up.sum()):2d}/{len(up)} {runs[up, 1].mean() if up.any() else float('nan'):.2f}m/s {100 * runs[:, 2].mean():.1f}%")
        print(name, "|", " | ".join(cells))


if __name__ == "__main__":
    main()
