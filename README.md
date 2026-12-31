# K1 Racing

KRoC 2027 Humanoid Autonomous Robot Racing 참가용 저장소입니다. 플랫폼은 ROBOTIS AI Sapiens K1이고, 목표는 우승입니다.

![실제 경기장에서 K1 17대가 함께 달리는 장면](docs/media/kros.gif)

실제 대회 경기장을 1:1 크기로 옮긴 MuJoCo 3D 시뮬레이션입니다(4배속). 우리와 상대 모두 최고 3m/s 안팎으로 달립니다. 4번째로 출발해 접촉 없이 68초, 6등으로 들어온 경기입니다. 24경기 평균은 12.7등이라 평균보다 잘된 경기입니다. 실물 K1 영상이 아닙니다. 가슴이 흰 로봇이 우리 K1이고 색이 있는 16대가 상대입니다. 빨간 점은 라이다가 물체로 찾은 점, 초록 점은 MPC가 예측한 궤적, 오른쪽 위는 라이다로 본 화면입니다.

- [원본 속도 영상](docs/media/kros.mp4)
- 콘과 상대는 로봇에 단 라이다(VLP-32C) 점구름에서 찾고, 회피 경로는 격자 계획기와 MPC가 만듭니다. **자기 위치는 아직 정답에 잡음을 더해 넣어 줍니다.**
- 접촉과 전도 없이 완주(매번 다른 배치): 1.0m/s 10랩 12/12, 1.5m/s 1랩 5/5, 높낮이 6cm 요철 1랩 5/5.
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

## 로봇 17대와 함께 달리기

![시험용 타원 트랙 경주](docs/media/field.gif)

아래 표는 시험용 타원 트랙에서 잰 값입니다.

상대 16대도 공식 K1 모형입니다. 걸음은 기록한 보행을 이동 거리에 맞춰 돌립니다. [영상](docs/media/field.mp4)은 접촉 없이 달린 45초입니다.

```bash
.venv/bin/python -m k1_race.field --races 12
.venv/bin/python -m k1_race.field --video runs/field.mp4 --seconds 45
```

확정된 대회 조건대로 콘은 트랙 양쪽 경계이고, 우리 K1과 상대 16대가 함께 달립니다(상대는 가끔 넘어집니다). 출발 줄은 매번 무작위입니다.

| 처음 보는 배치 36번, 1랩, 우리 최고 2.0m/s | 고치기 전 | 고친 뒤 |
|---|---|---|
| 완주 | 30 | 36 |
| 접촉 없음 | 25 | 36 |
| 넘어지지 않음 | 29 | 36 |
| 1등 | 15 | 17 |
| 평균 순위 | 7.7 | 4.7 |

고친 것은 네 가지입니다. 붙어 선 로봇과 콘을 머리 높이에서 나눠 인식하고, 라이다가 못 보는 바로 앞에 넘어진 로봇을 기억하고, 앞이 막히면 멈추지 않고 뒤에 붙어 틈을 기다리고, MPC가 트랙 끝을 지킵니다.

**앞 로봇과 부딪히지 않기.** 라이다는 공식 K1 모양의 상대를 0.7~11.5m에서 모두 찾았습니다(거리마다 120번, 위치 오차 약 0.1m). 접촉은 대부분 바로 앞 로봇이 갑자기 넘어지거나 설 때 났습니다. 그래서 앞 로봇이 급히 서도 멈출 수 있는 간격을 지키고, 브레이크를 1.0에서 2.0m/s²로 올렸습니다(미끄러운 땅을 포함한 급정지 216번에서 전도 0).

| 처음 보는 배치 88번(상대 0.5~1.0m/s 44번, 1.0~2.0m/s 44번) | 고치기 전 | 고친 뒤 |
|---|---|---|
| 접촉이 있던 경기 | 11 | 5 |
| 완주 | 85 | 85 |
| 평균 순위(느린 상대 / 빠른 상대) | 4.1 / 6.3 | 5.2 / 7.4 |

접촉은 줄었지만 표본이 작아 우연일 가능성이 남아 있고, 간격을 지키는 만큼 순위를 약 한 계단 잃습니다. 뒤나 옆에서 들이받는 상대는 시험하지 않았습니다.

**상대와 콘을 진짜 모양으로.** 위 두 표는 상대를 단순한 캡슐, 콘을 원기둥으로 두고 잰 값입니다. 공식 K1 모형과 뾰족한 콘으로 바꾼 뒤 새로 잰 48경기(1랩, 2.0m/s)는 완주 47, 접촉이 있던 경기 3, 우리가 넘어진 경기 1, 1등 24번, 평균 4.3등입니다. 이 중 24경기는 고치는 동안 본 배치입니다.

- 고칠 때 쓴 배치 24번에서는 완주 23, 접촉 없음 22였습니다. 남은 접촉 2건은 1.4m 앞 상대가 갑자기 우리 쪽으로 넘어진 경우입니다.
- 상대가 빽빽하게 막은 줄 뒤에서는 틈이 날 때까지 기다려 순위가 낮습니다.
- **가정:** 상대 속도 0.5~1.0m/s, 상대는 관절 물리 없이 우리를 피해 움직이는 K1 모형, 트랙 모양과 폭 4m, 콘 간격 2m와 높이 0.7m, 요철 4cm, 마찰 0.4. 잔디와 눈의 푹신함은 없고, 우리 위치는 정답에 잡음을 더해 줍니다. 상대가 더 빠르거나 거칠게 부딪히면 결과가 달라집니다.

## 실제 경기장에서 17대

![위에서 본 실제 경기장](docs/media/kros_top.png)

주최 측 지오펜스 좌표로 만든 경기장입니다. 좌표는 이 레포에 없고, 팀원은 `~/k1_race_data/kros`에 파일 세 개를 넣어 씁니다(`k1_race/kros.py`).

```bash
.venv/bin/python -m k1_race.field --map kros --races 12
.venv/bin/python -m k1_race.field --map kros --video runs/kros.mp4 --seconds 45
```

좌표 파일이 있으면 실제 경기장이 기본 맵입니다(`--map demo`는 시험용 타원). 크기는 1:1입니다. 시뮬레이터 안에서 재면 콘은 원본 경계선에서 최대 1cm, 레이스 라인은 평균 1.2cm, 최대 3.9cm 차이입니다.

같은 경기장을 Isaac Lab(Newton 물리)에도 만들었습니다. 여기서는 17대가 모두 관절 물리와 보행 정책으로 걷고 서로 부딪힙니다. 라이다와 MPC 시험은 MuJoCo에서 합니다.

```bash
scripts/kros_isaac.sh                                     # 창으로 보기
scripts/kros_isaac.sh --video runs/isaac.mp4 --seconds 40
```

![Isaac Lab에서 17대가 함께 걷는 장면](docs/media/kros_isaac.gif)

3배속이고, [원본 속도 영상](docs/media/kros_isaac.mp4)도 있습니다. 이 40초 주행에서 17대 중 12대가 끝까지 서 있었고 선두는 64m를 갔습니다. RTX 5060 Ti에서 실제 시간의 약 0.2배로 돕니다.

- 약간 푹신한 잔디(걸을 때 2~3cm 꺼짐, 높낮이 4cm, 마찰 0.4)와 경계선 위 2m 간격 콘은 가정입니다.
- 혼자 달리면 한 바퀴 약 58초입니다(20번 모두 완주, 1초 평균 최고 속도 약 3.0m/s). 설정값은 2.85m/s입니다. 푹신한 땅에서는 시킨 것보다 빨리 나가서, 3.0m/s로 설정하면 실제로 3.2m/s까지 나가고 8번 중 3번 넘어졌습니다(보정과 가속을 바꾼 세 조건에서도 36번 중 12번).
- 17대 경주(1랩, 처음 보는 배치 24개, 상대 최고 2.0~3.0m/s): 완주 20, 접촉이 있던 경기 8, 전도 4, 평균 12.7등, 1등 1번, 한 바퀴 중앙값 69초. 상대가 우리만큼 빠르면 무리 속에서 순위를 잃습니다.
- 우리 최고 2.5m/s, 상대 1.0~2.0m/s였을 때(다른 배치 24개)는 완주 23, 접촉 3, 전도 1, 평균 7.1등이었습니다.
- 이 경기장에서는 잔디로 더 배운 `k1_race_grass_v1`을 기본으로 씁니다. 우리 2.5m/s, 상대 1.0~2.0m/s의 배치 24개에서 `k1_race_v1`은 완주 22, 전도 3, 평균 7.9등, `k1_race_grass_v1`은 완주 24, 전도 0, 평균 6.2등이었습니다. 실물에는 아직 `k1_race_v1`이 들어 있습니다.

**구간별 속도.** 속도는 두 겹으로 정합니다. 계획기가 굽은 정도를 보고 매 순간 줄이고, 웹 패널에서 구간마다 상한을 정합니다. 패널의 "직선·곡선 자동 나누기"를 누르면 굽은 곳과 직선이 나뉘고 상한이 채워지며, 숫자를 고쳐 저장하면 됩니다. 자동으로 채운 상한은 안전 쪽이라 이 경기장에서 한 바퀴가 약 7초 느려집니다(최고 2.5m/s에서 61초가 68초로). 자동으로 나눈 뒤 곡선 값을 조금씩 올려 쓰세요.

**푹신한 땅의 속도 보정.** 보행 정책은 푹신한 땅에서 시킨 것보다 최대 1.4배 빠르게 나가다 넘어졌습니다. 실제 속도를 재서 명령을 줄입니다(`k1_race/core.py`).

## 러버콘으로 레이스 라인 따기

![콘 지도와 레이스 라인](docs/media/cone_map.png)

웹 패널에서 "기록 시작"을 누르고 조종기로 한 바퀴 걸으면 라이다로 찾은 콘이 지도에 모입니다. "기록 끝내기"를 누르면 왼쪽 콘과 오른쪽 콘을 Delaunay 삼각분할로 이어 가운데 선과 트랙 폭을 만들고, 그 안에서 덜 꺾이는 레이스 라인을 계산합니다(`k1_race/cones.py`, `k1_race/planner.py`). 콘이 모자라면 걸은 길을 그대로 씁니다. 달릴 때는 보이는 콘을 지도에 맞춰 위치가 밀린 만큼 되돌립니다.

시뮬레이션 결과입니다(콘 간격 2m, 높이 0.7m).

- 혼자 1.0m/s로 한 바퀴 걸어 만든 지도: 콘 78개를 모두 찾았고 위치 오차는 평균 1cm 이내, 가운데 선 오차는 평균 2cm입니다. 지도를 만들 때는 위치추정이 밀리지 않는다고 가정했습니다.
- 그 지도로 17대 경주를 1랩씩 8번(위치는 정답에 잡음을 더한 값):

| 지도와 위치 | 완주 | 접촉 | 위치 오차 평균 |
|---|---|---|---|
| 정답 트랙 | 8/8 | 0 | 0.08m |
| 콘으로 만든 지도 | 8/8 | 0 | 0.08m |
| 콘 지도, 위치가 초당 1.5cm와 0.05도씩 밀림, 콘으로 보정 | 8/8 | 0 | 0.08m |
| 같은 조건에서 보정 끔 | 8/8 | 6 | 1.14m |

- 레이스 라인: 혼자 최고 2.5m/s로 한 바퀴 37.0초에서 36.2초로 줄었습니다(각 4번). 17대 경주에서는 완주와 순위에 뚜렷한 차이가 없었습니다(각 16번).
- **한계:** 출발할 때 위치가 콘 간격의 절반(약 0.9m)보다 크게 어긋나 있으면 한 칸 밀려 맞을 수 있습니다. 양쪽 콘이 6m 넘게 보이지 않는 곳이 있으면 콘으로 만들지 않습니다.

## 경기장에서 맵 따기 (ROS 2)

![경기장 주행과 SLAM 맵](docs/media/venue_slam.png)

가드레일, 콘, 굴곡진 땅이 있는 시험용 경기장(`k1_race/venue.py`, 한 바퀴 133m)입니다. 실제 대회장 도면이 아닙니다.

```bash
scripts/sim_slam.sh runs/map1                     # K1이 한 바퀴 돌고 FAST-LIO2가 맵을 만든다(약 3분)
.venv/bin/python -m k1_race.map_view runs/map1    # 맵 그림과 트랙 파일
```

- MuJoCo K1이 `/velodyne_points`(10Hz)와 `/imu_sensor_broadcaster/imu`(250Hz)를 내보내고 `/cmd_vel`을 받습니다. 토픽 이름은 실물과 같습니다.
- 맵을 딸 때 로봇은 정답 위치로 길을 따라가고, FAST-LIO2는 라이다와 IMU만 받습니다. 정답과 비교한 위치 오차는 1회 주행에서 평균 4.0cm, 최대 13cm였습니다.
- 걸을 때 허리가 최대 19도 돌아 골반 IMU와 상체 라이다의 방향이 어긋납니다. 허리 관절각으로 되돌리지 않으면 같은 오차가 6.7m로 커집니다.
- [spark-fast-lio](https://github.com/MIT-SPARK/spark-fast-lio)를 빌드한 작업 공간이 필요합니다(`LIO_WS`로 지정).

[주행과 맵 영상](docs/media/venue_slam.mp4), [맵 그림](docs/media/venue_map.jpg), [학습 일지](docs/training_log.md)

## 하드웨어 장착

머리를 떼고 라이다를 목 위에 다는 방법, GPS와 안테나 자리, 브래킷은 [hardware/README.md](hardware/README.md)에 있습니다.

## 실제 K1에서 실행

위치추정(`/race/odom`)과 장애물 인식(`/race/obstacles`)이 없으면 로봇은 출발하지 않습니다. 두 노드는 시뮬레이션에서만 확인했습니다.

| 노드 | 입력 | 출력 |
|---|---|---|
| `ros2 run k1_race localizer` | `/gps/position`(트랙 좌표 PointStamped), IMU, `/cmd_vel` | `/race/odom` |
| `ros2 run k1_race lidar` | `/velodyne_points`(PointCloud2), IMU, `/joint_states`(허리 각도), `/race/odom` | `/race/obstacles` |

실물에서 쓰기 전에 할 일: GPS 위경도를 트랙 좌표로 바꾸는 노드, 출발 전 방향 맞추기(`yaw_offset`), 라이다 장착 위치(`mount`) 실측, 허리가 왼쪽으로 돌 때 `waist_yaw_joint`가 +인지 확인.

라이다 노드는 허리 각도로 점을 골반 방향으로 되돌립니다. MuJoCo K1이 1.0m/s로 걸을 때 콘 위치 오차는 평균 46cm에서 8cm로 줄었습니다(2.5~8m 거리의 콘, 148번 스캔).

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

## 달리기 정책

![공식 정책과 비교](docs/media/policy_compare.gif)

공식 보행 정책에서 이어 배운 `policies/k1_race_v1`은 시뮬에서 요철과 미끄럼을 견디며 2.5m/s로 걷습니다. 보상, 벌점, 험지, 비교 결과는 [보행 정책 문서](docs/walking_policy.md)에 정리했습니다. 실물에서는 아직 시험하지 않았습니다.

### 험지 걷기

![네 가지 험지](docs/media/rough_walk.gif)

풀밭 후보 정책 `policies/k1_race_grass_v1`이 1.5m/s 명령으로 걷는 장면입니다(시드 0, 넷 다 10초 동안 안 넘어짐). [영상](docs/media/rough_walk.mp4)

![푹 꺼지는 땅 비교](docs/media/soft_compare.gif)

약 7cm 꺼지는 땅에서 같은 명령을 준 비교입니다. 지금 정책은 6초에 넘어지고 후보는 끝까지 걷습니다. 한 번 찍은 장면이고, 48번씩 잰 값은 지금 정책 25번, 후보 48번 버팀입니다. 다만 후보는 제자리에서 바로 빠르게 출발하지 못하고, 깊이 8cm 구덩이에서 48번 중 39번만 버텨 합격 기준에 못 미쳤습니다. 실물에는 `k1_race_v1`을 씁니다. [영상](docs/media/soft_compare.mp4)

## 달리기 학습

```bash
scripts/setup_isaaclab.sh                         # /mnt/data/cyclo_lab에 Isaac Lab 3.0과 Newton 설치
scripts/train_k1.sh K1-Race-Ground-v0 --num_envs 2048
```

눈길과 요철을 넣은 과제는 `training/k1_race_tasks.py`에 있습니다. ROBOTIS가 배포한 보행 정책에서 이어서 배웁니다. 실패까지 적은 기록은 [학습 일지](docs/training_log.md)에 있습니다.

```bash
scripts/portfolio.sh <실행 이름> 500 1000 3000     # 비교표, 학습 곡선, 전후 영상
```

## 시험

```bash
.venv/bin/python -m pytest tests                  # ROS 시험은 build_ros.sh와 source 뒤에 함께 돈다
```
