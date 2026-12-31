# 학습한 보행 정책

`k1_race_v1`은 [ROBOTIS ai_sapiens](https://github.com/ROBOTIS-GIT/ai_sapiens)의 `walk_natural`(Apache License 2.0)을 불러와 추가 학습으로 가중치를 바꾼 것입니다. `params/sim2real.yaml`도 같은 파일에서 명령 범위만 고쳤습니다. 원본 라이선스 조건을 따릅니다.

시뮬레이션에서만 확인했습니다. 실물에는 하네스 저속 시험부터 거쳐 올립니다. 만든 방법과 성능은 [보행 정책 문서](../docs/walking_policy.md)에 있습니다.

`k1_race_grass_v1`은 `k1_race_v1`에서 꺼지는 풀밭과 숨은 구덩이로 6,000회 더 배운 것 중 4,100회째입니다. 푹신한 땅에는 이쪽이, 미끄럽고 울퉁불퉁한 땅의 빠른 속도에는 `k1_race_v1`이 낫습니다. 합격 기준 가운데 구덩이 항목을 넘지 못해 아직 후보입니다([학습 일지](../docs/training_log.md)). **멈춘 상태에서 2.0m/s 이상을 한 번에 주면 출발하지 않습니다**(`k1_race_v1`은 2.5m/s부터). 1.5m/s² 이하로 올리면 출발합니다.
