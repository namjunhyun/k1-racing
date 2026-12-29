# K1 Racing

KRoC 2027 Humanoid Autonomous Robot Racing 참가용 저장소입니다. 플랫폼은 ROBOTIS AI Sapiens K1이고, 목표는 우승입니다.

![MuJoCo에서 K1이 콘을 피하고 상대를 추월하는 장면](docs/media/k1_overtake.gif)

MuJoCo 3D 시뮬레이션입니다(1.5배속). 실물 K1 영상이 아닙니다. 흰 선은 트랙 경계, 초록 점은 로봇이 고른 경로, 파란 기둥은 상대 로봇입니다.

- 한 바퀴 영상: [배치 A](docs/media/k1_lap_a.mp4), [배치 B](docs/media/k1_lap_b.mp4)
- 10랩 경주 40번(콘 4개, 상대 1대, 최고 1.0m/s)을 접촉과 전도 없이 모두 완주했습니다. 콘과 로봇의 위치는 정답에 잡음을 더해 넣어 줍니다.
- [설계 문서와 로드맵](docs/superpowers/specs/2026-12-29-k1-racing-design.md)
- [레이스 코어 구현 계획과 진행 상황](docs/superpowers/plans/2026-12-29-race-core.md)

## 웹 패널 바로 보기

```bash
python3 -m k1_race.sim --panel
```

http://127.0.0.1:8080 을 엽니다. 아이디는 아무거나, 비밀번호는 `demo`입니다. 트랙 따기, 구간 나누기, 파라미터 조정, 시작과 안전정지를 가상 로봇으로 해 볼 수 있습니다. NumPy만 있으면 됩니다.

![웹 패널](docs/media/panel.png)

## MuJoCo로 K1 달리기

```bash
scripts/fetch_k1.sh                                # 로보티즈 공식 모델과 보행 정책 받기
python3 -m venv --system-site-packages .venv
.venv/bin/pip install mujoco onnxruntime pyyaml numpy
.venv/bin/python -m k1_race.mujoco_sim --panel            # 같은 패널로 MuJoCo K1 조종
.venv/bin/python -m k1_race.mujoco_sim --races 20 --laps 10
.venv/bin/python -m k1_race.mujoco_sim --video runs/race.mp4
```

## 실제 K1에서 실행

위치추정(`/race/odom`)과 장애물 인식(`/race/obstacles`) 노드는 아직 없습니다. 둘이 없으면 로봇은 출발하지 않습니다.

```bash
scripts/build_ros.sh
source install/setup.bash
K1_PANEL_PASSWORD='정한 비밀번호' ros2 run k1_race race --ros-args \
  -p robot_config:=$PWD/config/robot.json -p data_dir:=$HOME/k1_race_data
```

- K1은 `rmw_zenoh_cpp`를 씁니다. 이 노드도 같은 RMW로 실행해야 통신됩니다.
- 패널은 암호화되지 않은 HTTP입니다. 팀 전용 망에서만 엽니다.
- `config/robot.json`의 `verified_vmax`는 실제 로봇에서 안전하게 걸은 속도까지만 올립니다. `yaw_capacity`, `wz_ff`, `wz_ki`는 MuJoCo에서 잰 값이라 실물로 다시 재야 합니다.

## 시험

```bash
/usr/bin/python3 -m pytest tests                  # ROS 시험은 build_ros.sh와 source 뒤에 함께 돈다
.venv/bin/python -m pytest tests/test_mujoco.py
```
