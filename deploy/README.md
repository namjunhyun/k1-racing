# K1 실물에 k1_race_v1 올리기

상한은 **전진 2.5m/s(시속 9km)** 입니다. 후진 0.5, 옆 0.3m/s, 회전 1.0rad/s.
시뮬레이션에서만 확인한 정책입니다.

## 설치

랜선으로 직접 연결한 PC에서 복사하면 K1에 인터넷이 없어도 됩니다. `k1`은 `root@k1-<일련번호>.local`입니다([공식 접속 안내](https://docs.robotis.com/docs/systems/aisapiens/development_guide/ssh)).

```bash
ssh k1 mkdir -p /data/k1-racing
scp -r deploy policies k1:/data/k1-racing/
ssh k1 /data/k1-racing/deploy/install_k1.sh /data/ai_sapiens
```

공식 설정의 `velocity_walk_natural`이 읽는 정책 한 줄만 바꿉니다. 원래 설정은 `k1_config.yaml.before_race`에 남습니다.

```bash
/data/k1-racing/deploy/install_k1.sh /data/ai_sapiens --undo   # 공식 정책으로 되돌리기
```

공식 설치처럼 `--symlink-install`로 빌드했다고 봅니다. 아래 1번 로그에 `k1_race_v1`이 안 보이면 컨테이너에서 `cb`로 다시 빌드합니다.

## 시작

로봇은 하네스에 매달고 Damping 상태로 둡니다.

1. **관절 명령을 끄고 확인.** 자동으로 떠 있는 sim2real을 먼저 멈춥니다. 두 개가 같이 돌면 안 됩니다.

   ```bash
   cycloctl service status
   cycloctl service stop --container ai_sapiens --name ai_sapiens_sim2real
   docker exec -it ai_sapiens bash    # 아래는 컨테이너 안
   ros2 launch ai_sapiens_sim2real ai_sapiens_sim2real.launch.py command_publisher_enabled:=false
   ```

   로그에 `k1_race_v1` 경로가 나오고 오류가 없어야 합니다. 처음에는 TensorRT 변환에 몇 초 걸립니다.
2. Ctrl-C로 끄고 컨테이너 밖에서 `cycloctl service start --container ai_sapiens --name ai_sapiens_sim2real`.

## 조종기 (RadioMaster Pocket 기본 설정)

| 조작 | 채널 |
|---|---|
| 전진(+), 후진(-) | CH3. **가운데가 정지, 맨 아래는 후진** |
| 옆걸음 | CH4 |
| 회전 | CH1 |
| Damping / ReadyPose / 보행 | CH7 아래 / 가운데 / 위(CH6은 아래) |
| 자율주행 | CH8 위 |

- 스틱은 비율입니다. 20%가 0.5m/s, 40%가 1.0m/s, 끝이 2.5m/s입니다.
- 스틱에는 가속 제한이 없습니다. 끝까지 갈 때는 2초 이상에 걸쳐 밉니다. 멈춘 상태에서 한 번에 끝까지 밀면 시뮬에서는 출발하지 못했습니다.
- 멈출 때 더 가는 거리(시뮬): 0.5m/s 약 0.3m, 1m/s 약 0.6m, 2m/s 최대 2.2m. 앞을 넉넉히 비웁니다.

## 순서

- [ ] 로봇이 rev3인지 확인(정책은 rev3 모델로 학습)
- [ ] 서 있을 때와 몸을 앞, 옆으로 기울일 때 `/imu_sensor_broadcaster/imu` 자세가 맞는 방향으로 변하는지 확인
- [ ] 공식 정책으로 모드 전환, 스틱 방향, Damping 확인
- [ ] 하네스: ReadyPose → 발 닿게 내리기 → CH3 가운데 확인 → 보행 모드, 제자리 1분
- [ ] 하네스: 스틱 10~20% 전진, 옆, 회전, 정지
- [ ] 평지: 40% → 60% → 80% → 100%. 단계마다 3번 연속 안 넘어지면 다음
- [ ] 잔디에서 20%부터 다시

한 명은 항상 CH7을 잡습니다. **Damping은 버티는 힘을 풀어 로봇이 주저앉습니다.** 공식 안전장치는 보행 중 약 115도 넘게 기울어야 걸리므로, 넘어지기 시작하면 사람이 먼저 Damping으로 내립니다.
