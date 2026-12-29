#!/usr/bin/env bash
# K1 보행 학습 환경: ROBOTIS cyclo_lab + Isaac Lab 3.0 (Newton 물리). Isaac Sim 없이 돈다.
# 하드디스크에 모두 넣는다. 중간에 끊겨도 다시 실행하면 이어 간다.
set -eo pipefail
root=${CYCLO_ROOT:-/mnt/data/cyclo_lab}
[ -d "$root/.git" ] || git clone -q https://github.com/ROBOTIS-GIT/cyclo_lab.git "$root"
cd "$root"
git checkout -q fa320afe4ff289077d6baaa8ef97024aff0c98d0
# 쓰는 것만 받는다. Arena(물체 조작)는 수 GB라 뺀다.
git submodule update --init --depth 1 third_party/IsaacLab third_party/ai_sapiens
export UV_CACHE_DIR=/mnt/data/uv_cache UV_PROJECT_ENVIRONMENT="$root/.venv" UV_HTTP_TIMEOUT=600 UV_HTTP_RETRIES=12
cd third_party/IsaacLab
uv sync --frozen --python 3.12 --extra importers
uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" --no-deps -e "$root/source/cyclo_lab"
uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" toml
uv pip install --python "$UV_PROJECT_ENVIRONMENT/bin/python" --no-deps onnx ml_dtypes onnxruntime
"$UV_PROJECT_ENVIRONMENT/bin/python" -c "import torch, newton, isaaclab; print('torch', torch.__version__, 'CUDA', torch.cuda.is_available(), 'newton', newton.__version__)"
