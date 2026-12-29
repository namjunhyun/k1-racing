"""딴 맵을 위에서 본 그림으로 그리고, 지나온 길에서 트랙 파일을 만든다.

  .venv/bin/python -m k1_race.map_view runs/map1
"""
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

from .mapping import score  # noqa: E402
from .track import Track, build_centerline  # noqa: E402

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"


def one_lap(xy):
    """출발점으로 처음 돌아올 때까지만 남긴다."""
    far = np.cumsum(np.r_[0, np.linalg.norm(np.diff(xy, axis=0), axis=1)])
    back = np.nonzero((far > 20) & (np.linalg.norm(xy - xy[0], axis=1) < 1.5))[0]
    if not len(back):
        return xy
    near = back[back < back[0] + 400]
    return xy[: near[np.argmin(np.linalg.norm(xy[near] - xy[0], axis=1))]]


def main():
    out = Path(sys.argv[1])
    z = np.load(out / "map.npz")
    pts, slam, truth = z["points"], z["slam"], z["truth"]
    moved = slam[np.linalg.norm(slam[:, 1:3] - slam[0, 1:3], axis=1) > 0.3][0, 0]
    path = slam[slam[:, 0] >= moved]
    result, rot, move = score(path, truth)
    # 달리며 좌우로 흔들린 것을 0.5초 평균으로 편다
    step = max(1, round(0.1 / np.median(np.diff(path[:, 0]))))
    xy = path[::step, 1:3]
    kernel = np.ones(9) / 9
    xy = np.column_stack([np.convolve(np.pad(xy[:, k], 4, "edge"), kernel, "valid") for k in (0, 1)])
    track = Track.new(build_centerline(one_lap(xy)), 2.0, 2.0)
    track.save(out / "track.json")
    fig, ax = plt.subplots(figsize=(12, 9), dpi=130, facecolor="#0e131b")
    ax.set_facecolor("#0e131b")
    font = font_manager.FontProperties(fname=FONT, size=13)
    order = np.argsort(pts[:, 2])
    shown = order[::max(1, len(order) // 700_000)]
    ax.scatter(*pts[shown, :2].T, c=np.clip(pts[shown, 2], -1.5, 2.5), s=0.15, cmap="viridis", linewidths=0)
    ref = (truth[:, 1:] - move) @ rot
    ax.plot(*ref[:, :2].T, color="white", lw=2.6, label="실제로 지나간 길(정답)")
    ax.plot(*path[:, 1:3].T, color="#ff5a4d", lw=1.1, label="FAST-LIO2가 추정한 길")
    ax.set_aspect("equal")
    ax.set_xlim(np.percentile(pts[:, 0], [0.5, 99.5]))
    ax.set_ylim(np.percentile(pts[:, 1], [0.5, 99.5]))
    ax.tick_params(colors="#9fb0c3")
    ax.legend(prop=font, facecolor="#1a2230", labelcolor="white", loc="upper right")
    ax.set_title(f"이동 거리 {result['path_m']:.0f}m, 위치 오차 평균 {100 * result['ate_rmse_m']:.1f}cm, "
                 f"최대 {100 * result['ate_max_m']:.1f}cm", fontproperties=font, color="white")
    fig.savefig(out / "map.png", bbox_inches="tight")
    print({k: round(v, 3) for k, v in result.items()}, "트랙", round(track.length, 1), "m")


if __name__ == "__main__":
    main()
