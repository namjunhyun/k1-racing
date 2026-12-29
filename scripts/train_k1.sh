#!/usr/bin/env bash
# K1 보행 학습. 예: scripts/train_k1.sh K1-Race-Ground-v0 --num_envs 2048 --max_iterations 3000
set -eo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
root=${CYCLO_ROOT:-/mnt/data/cyclo_lab}
task=$1; shift
cd "$root"
# ROS와 conda가 넣은 경로가 섞이지 않게 비우고 시작한다.
# URDF 변환기의 PhysX 스키마는 늦게 등록돼 못 찾는다. 시작할 때 경로를 알려 준다.
schemas=$root/.venv/lib/python3.12/site-packages/isaacsim/asset/importer/utils/impl/schemas
exec env -u LD_LIBRARY_PATH -u CONDA_PREFIX -u AMENT_PREFIX_PATH PYTHONPATH="$repo/training" OPENBLAS_NUM_THREADS=1 PXR_PLUGINPATH_NAME="$schemas" \
  nice -n 5 .venv/bin/python scripts/reinforcement_learning/rsl_rl/train.py \
  --external_callback k1_race_tasks.register --task "$task" --headless "$@"
