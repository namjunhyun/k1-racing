#!/usr/bin/env bash
# 경기장에서 K1이 한 바퀴 돌며 FAST-LIO2로 맵을 딴다. 결과: $1/map.npz, result.json
# 이 PC 안에서만 통신한다. 실제 로봇과 섞이지 않게 도메인도 따로 쓴다.
set -eo pipefail
cd "$(dirname "$0")/.."
out=${1:-runs/map}; shift || true
source /opt/ros/jazzy/setup.bash
source "${LIO_WS:-$HOME/g1_isaac_nav_ws}/install/local_setup.bash"
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST ROS_DOMAIN_ID=${SIM_DOMAIN:-77} OPENBLAS_NUM_THREADS=1
mkdir -p "$out"; rm -f "$out/result.json" "$out/map.npz"
trap 'kill $lio $rec 2>/dev/null || true' EXIT
ros2 run spark_fast_lio spark_lio_mapping --ros-args --params-file config/fast_lio_vlp32c.yaml \
  -r lidar:=/velodyne_points -r imu:=/imu_sensor_broadcaster/imu > "$out/lio.log" 2>&1 & lio=$!
.venv/bin/python -m k1_race.mapping "$out" & rec=$!
sleep 2
.venv/bin/python -m k1_race.mujoco_ros --drive "$@"
wait $rec
pkill -P $lio 2>/dev/null || true
