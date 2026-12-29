"""학습 기록(train.py 출력)에서 곡선 그림을 만든다. 실패한 시도도 함께 그린다.

  .venv/bin/python training/curves.py runs/portfolio/curves.png "이름=기록.log" ["이름=기록.log" ...]
"""
import re
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

FONT = font_manager.FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", size=11)
SHOW = {"Mean episode length": ("넘어지지 않고 버틴 시간 [초] (최대 20)", 0.02),
        "Metrics/base_velocity/error_vel_xy": ("속도 오차 [m/s]", 1),
        "Curriculum/terrain_levels": ("지형 난이도 (0~7)", 1),
        "Curriculum/top_speed": ("최고 속도 명령 [m/s]", 1)}
COLORS = ["#2a78d6", "#c9552b", "#7a7f87", "#b08a1e", "#7d5bb5"]


def read(path):
    rows, n = {k: [] for k in SHOW}, None
    for line in open(path, errors="ignore"):
        if m := re.search(r"Learning iteration (\d+)/", line):
            n = int(m[1])
        for key in SHOW:
            if n is not None and key + ":" in line:
                rows[key].append((n, float(line.split(":")[-1])))
    return {k: np.array(v) for k, v in rows.items()}


fig, axes = plt.subplots(2, 2, figsize=(12, 7), dpi=130, layout="constrained")
for color, item in zip(COLORS, sys.argv[2:]):
    name, _, path = item.partition("=")
    for ax, (key, data) in zip(axes.flat, read(path).items()):
        if len(data):
            ax.plot(data[:, 0], data[:, 1] * SHOW[key][1], color=color, lw=1.8, label=name)
for ax, (title, _) in zip(axes.flat, SHOW.values()):
    ax.set_title(title, fontproperties=FONT, loc="left")
    ax.set_xlabel("학습 회차", fontproperties=FONT)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
axes[0, 0].legend(prop=FONT, frameon=False)
fig.savefig(sys.argv[1])
