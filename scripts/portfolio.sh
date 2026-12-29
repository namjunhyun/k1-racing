#!/usr/bin/env bash
# 학습 실행 하나를 비교표, 곡선, 전후 영상으로 정리한다.  scripts/portfolio.sh <실행 이름> <회차...>
set -euo pipefail
cd "$(dirname "$0")/.."
root=${CYCLO_LAB:-/mnt/data/cyclo_lab}; name=$1; shift
run=$(ls -d "$root"/logs/rsl_rl/k1_race_ground/*_"$name"); out=runs/portfolio/$name; mkdir -p "$out"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
top=$(grep -oP 'top_speed: \K[\d.]+' "/mnt/data/k1_train_$name.log" | tail -1)
"$root/.venv/bin/python" training/export_policy.py "$run" "$out/policies" "$@" --top "$top"
python3 training/terms.py "/mnt/data/k1_train_$name.log" "$@" > "$out/terms.txt"
.venv/bin/python training/curves.py "$out/curves.png" \
  "처음부터 학습(실패)=/mnt/data/k1_train_snow1.log" "공식 정책에서 이어 학습 1차(무너짐)=/mnt/data/k1_train_snow4.log" \
  "2차(서서히 나빠짐)=/mnt/data/k1_train_snow5.log" "최종=/mnt/data/k1_train_$name.log"
.venv/bin/python -m k1_race.bench walk_natural $(printf "$out/policies/%s " "$@") --seeds 12 | tee "$out/bench.txt"
.venv/bin/python -m k1_race.clip "$out/compare.mp4" "공식 정책=walk_natural" "학습 ${!#}회=$out/policies/${!#}" --friction 0.2 --speed 1.5
