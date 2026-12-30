#!/usr/bin/env bash
# K1의 보행(Velocity)을 k1_race_v1으로 바꾼다. 컨테이너 밖, K1의 ai_sapiens 저장소가 있는 곳에서 실행한다.
#   deploy/install_k1.sh <ai_sapiens 경로>          설치
#   deploy/install_k1.sh <ai_sapiens 경로> --undo   공식 정책으로 되돌리기
# 실행 중인 프로그램은 건드리지 않는다. 컨테이너 안에서 ai_sapiens_sim2real을 다시 시작해야 바뀐다.
set -euo pipefail
repo=${1:?"ai_sapiens 저장소 경로를 주세요"}
name=k1_race_v1
here=$(cd "$(dirname "$0")/.." && pwd)
config=$repo/ai_sapiens_sim2real/config/k1_config.yaml
assets=$repo/docker/workspace/ai_sapiens_sim2real_external_assets/k1/locomotion/velocity
from=locomotion/velocity/walk_natural to=locomotion/velocity/$name
[ "${2:-}" = --undo ] && { t=$from; from=$to; to=$t; }
[ -f "$config" ] || { echo "설정 파일이 없습니다: $config"; exit 1; }
if [ "${2:-}" != --undo ]; then
  mkdir -p "$assets/$name"
  cp -r "$here/policies/$name/exported" "$here/policies/$name/params" "$assets/$name/"
  cmp "$here/policies/$name/exported/policy.onnx" "$assets/$name/exported/policy.onnx"
fi
if grep -qE "asset: $to\$" "$config"; then
  echo "이미 $to 입니다"
else
  [ "$(grep -cE "asset: $from\$" "$config")" = 1 ] || { echo "설정에서 $from 을 하나만 찾지 못했습니다. 바꾸지 않았습니다"; exit 1; }
  [ -f "$config.before_race" ] || cp "$config" "$config.before_race"
  sed -i -E "s#asset: $from\$#asset: $to#" "$config"
fi
grep -nE "asset: locomotion/velocity" "$config"
[ "${2:-}" = --undo ] || grep -nA3 lin_vel_x "$assets/$name/params/sim2real.yaml"
echo "완료. 로봇을 받친 뒤 ai_sapiens_sim2real을 다시 시작하세요"
