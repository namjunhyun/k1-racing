#!/usr/bin/env bash
# 학습 곡선을 브라우저로 본다: http://localhost:6006  (이 PC에서만 열린다)
root=${CYCLO_LAB:-/mnt/data/cyclo_lab}
exec env -u PYTHONPATH -u LD_LIBRARY_PATH "$root/.venv/bin/python" -m tensorboard.main \
  --logdir "$root/logs/rsl_rl/k1_race_ground" --host 127.0.0.1 --port "${1:-6006}" --reload_interval 15
