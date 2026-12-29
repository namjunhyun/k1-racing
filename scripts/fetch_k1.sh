#!/usr/bin/env bash
# 로보티즈 공식 K1 모델과 보행 정책(Apache-2.0)을 external/에 받는다. 버전은 고정한다.
set -euo pipefail
cd "$(dirname "$0")/.."
commit=99784a7
dest=external/ai_sapiens
[ -d "$dest" ] || git clone --filter=blob:none --no-checkout https://github.com/ROBOTIS-GIT/ai_sapiens "$dest"
cd "$dest"
git sparse-checkout set --no-cone /LICENSE /ai_sapiens_interfaces/ /ai_sapiens_description/mujoco/k1_rev3/ \
  /ai_sapiens_description/meshes/k1_rev3/ /ai_sapiens_sim2real/config/ /ai_sapiens_sim2real/assets/k1/locomotion/ \
  /ai_sapiens_sim2real/assets/k1/mimic/lie_and_get_up/
git checkout -q "$commit"
echo "준비됨: $dest ($commit)"
