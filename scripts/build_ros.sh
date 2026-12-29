#!/usr/bin/env bash
# ROS 2 패키지 빌드. conda 파이썬이 앞에 있으면 메시지가 엉뚱한 버전으로 빌드되므로 시스템 파이썬을 못박는다.
set -eo pipefail
cd "$(dirname "$0")/.."
source /opt/ros/jazzy/setup.bash
export PATH="/usr/bin:$PATH"
colcon build --base-paths . external/ai_sapiens/ai_sapiens_interfaces --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
