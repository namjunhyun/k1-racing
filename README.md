# K1 Racing

KRoC 2027 Humanoid Autonomous Robot Racing 참가용 저장소입니다. 플랫폼은 ROBOTIS AI Sapiens K1이고, 목표는 우승입니다.

![MuJoCo에서 K1이 라이다로 상대를 찾아 추월하는 장면](docs/media/k1_lidar_mpc.gif)

MuJoCo 3D 시뮬레이션입니다(1.5배속). 실물 K1 영상이 아닙니다. 빨간 점은 라이다가 물체로 찾은 점, 초록 점은 MPC가 예측한 궤적, 오른쪽 위는 라이다로 본 화면입니다.

- [한 바퀴 영상](docs/media/k1_lidar_mpc.mp4)
- 콘과 상대는 로봇에 단 라이다(VLP-32C) 점구름에서 찾고, 회피 경로는 격자 계획기와 MPC가 만듭니다. **자기 위치는 아직 정답에 잡음을 더해 넣어 줍니다.**
- 1랩 완주(접촉과 전도 없음, 매번 다른 배치): 1.0m/s 9/9, 1.5m/s 5/5, 높낮이 6cm 요철 5/5. 10랩 경주는 이 방식으로 다시 재는 중입니다.
- [설계 문서와 로드맵](docs/superpowers/specs/2026-12-29-k1-racing-design.md)
- [레이스 코어 구현 계획과 진행 상황](docs/superpowers/plans/2026-12-29-race-core.md)

## 웹 패널 바로 보기

```bash
python3 -m k1_race.sim --panel
```

http://127.0.0.1:8080 을 엽니다. 아이디는 아무거나, 비밀번호는 `demo`입니다. 트랙 따기, 구간 나누기, 파라미터 조정, 시작과 안전정지를 가상 로봇으로 해 볼 수 있습니다. NumPy, SciPy, OSQP가 필요합니다(`pip install numpy scipy osqp`).

![웹 패널](docs/media/panel.png)

## MuJoCo로 K1 달리기

```bash
scripts/fetch_k1.sh                                # 로보티즈 공식 모델과 보행 정책 받기
python3 -m venv --system-site-packages .venv
.venv/bin/pip install mujoco onnxruntime pyyaml numpy scipy osqp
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

- 노드를 실행하는 파이썬에 `osqp`가 있어야 합니다(ROS 저장소에 없어 pip로 설치).

## 달리기 학습

```bash
scripts/setup_isaaclab.sh                         # /mnt/data/cyclo_lab에 Isaac Lab 3.0과 Newton 설치
scripts/train_k1.sh K1-Race-Ground-v0 --num_envs 2048
```

눈길과 요철을 넣은 과제는 `training/k1_race_tasks.py`에 있습니다.

## 시험

```bash
.venv/bin/python -m pytest tests                  # ROS 시험은 build_ros.sh와 source 뒤에 함께 돈다
```
