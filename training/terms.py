"""학습 기록에서 보상 항목이 회차마다 어떻게 변했는지 표로 본다.  python3 training/terms.py 기록.log [회차 ...]"""
import re
import sys

rows, n = {}, None
for line in open(sys.argv[1], errors="ignore"):
    if m := re.search(r"Learning iteration (\d+)/", line):
        n = int(m[1])
        rows[n] = {}
    elif n is not None and (m := re.match(r"\s*([\w/ ]+): (-?[\d.]+)\s*$", line)):
        rows[n][m[1].split("/")[-1].strip()] = float(m[2])
last = max(rows) - 1
cols = [c for c in map(int, sys.argv[2:]) if c < last] + [last]
print(f"{'회차':30s}", *[f"{c:9d}" for c in cols])
for key in rows[last]:
    got = [[rows[j][key] for j in range(max(0, c - 4), c + 1) if key in rows.get(j, {})] for c in cols]
    mean = [sum(g) / len(g) if g else float("nan") for g in got]
    if max(map(abs, mean)) > 0.02 and "steps" not in key.lower():
        print(f"{key:32s}", *[f"{v:9.3f}" for v in mean])
