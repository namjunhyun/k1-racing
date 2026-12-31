#!/usr/bin/env bash
# 실제 경기장 + K1 17대 Isaac 장면. 옵션은 training/kros_isaac.py --help
set -eo pipefail
repo=$(cd "$(dirname "$0")/.." && pwd)
root=${CYCLO_ROOT:-/mnt/data/cyclo_lab}
schemas=$root/.venv/lib/python3.12/site-packages/isaacsim/asset/importer/utils/impl/schemas
exec env -u LD_LIBRARY_PATH -u CONDA_PREFIX -u AMENT_PREFIX_PATH PYTHONPATH= OPENBLAS_NUM_THREADS=1 PXR_PLUGINPATH_NAME="$schemas" \
  nice -n 5 "$root/.venv/bin/python" "$repo/training/kros_isaac.py" "$@"
