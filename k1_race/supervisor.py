"""로봇으로 나가는 명령을 혼자 책임지는 상태 기계 (설계 문서 4.5).

안전정지는 원인이 사라져도 풀리지 않는다. 새 시작 명령이 있어야 다시 달린다.
"""
import math
from dataclasses import dataclass

IDLE, READY, RACE, SAFE_STOP, FALLEN, GETUP = "IDLE", "READY", "RACE", "SAFE_STOP", "FALLEN", "GETUP"

ODOM_TIMEOUT = 0.5
OPERATOR_TIMEOUT = 0.5
STATUS_TIMEOUT = 0.5
IMU_TIMEOUT = 0.2
FALL_TILT = 1.0        # [rad] K1 자체 보호는 2.0rad라 누운 상태를 못 잡는다
FALL_HOLD = 0.2
UPRIGHT_TILT = 0.35
STILL_GYRO = 0.3       # [rad/s]
STILL_HOLD = 1.0
READY_POSE_TIME = 3.0
GETUP_TIMEOUT = 20.0
REFUSED = 1.5          # 이 시간 안에 기립이 시작되지 않으면 옆으로 누운 것으로 본다
ROLL_TIME = 3.5        # 팔다리를 펴서(ZeroPose) 엎드리거나 눕게 굴린다
GETUP_TRIES = 3
REQUEST_PERIOD = 0.5
SIDE_LIMIT = 0.3       # [m/s]


@dataclass
class Inputs:
    """age는 마지막 수신 후 지난 시간[s]. 한 번도 못 받았으면 inf."""
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0
    odom_age: float = math.inf
    imu_age: float = math.inf
    operator_age: float = math.inf
    status_age: float = math.inf
    operator_stop: bool = False
    tilt: float = 0.0
    gyro: float = 0.0
    mode: str = ""
    authority: str = ""
    rc_ok: bool = False
    finished: bool = False


@dataclass
class Output:
    vx: float
    vy: float
    wz: float
    state: str
    reason: str
    mode_request: str | None = None


class Supervisor:
    def __init__(self, robot):
        self.robot = robot
        self.state, self.reason = IDLE, "점검 전"
        self.vx = 0.0
        self._start = False
        self._stop = None
        self._t = None
        self._tilt_since = self._still_since = self._up_since = None
        self._phase = None
        self._phase_t = 0.0
        self._tries = 0
        self._resume = False
        self._requested_at = -math.inf

    def start(self):
        self._start = True

    def stop(self, why):
        self._stop = why

    def problem(self, i):
        """달리면 안 되는 이유. 없으면 None."""
        if self.robot["require_operator_link"] and i.operator_age > OPERATOR_TIMEOUT:
            return "운영요원 정지 장치 신호 없음"
        if i.operator_stop:
            return "운영요원 정지 요청"
        if i.status_age > STATUS_TIMEOUT:
            return "K1 상태 신호 없음"
        if not i.rc_ok:
            return "RC 조종기 신호 없음"
        if i.authority != "API":
            return "RC에서 API 권한을 켜지 않음"
        if i.imu_age > IMU_TIMEOUT or not (math.isfinite(i.tilt) and math.isfinite(i.gyro)):
            return "IMU 신호 없음"
        if i.odom_age > ODOM_TIMEOUT:
            return "위치추정 신호 없음"
        return None

    def step(self, now, i):
        dt = 0.0 if self._t is None else min(0.2, max(0.0, now - self._t))
        self._t = now
        start, self._start = self._start, False
        stop, self._stop = self._stop, None
        problem = self.problem(i)
        if stop:
            start = False
        fallen = self._held("_tilt_since", i.tilt > FALL_TILT, now, FALL_HOLD)
        request = None

        not_walking = "K1이 보행(Velocity) 모드가 아님" if i.mode != "Velocity" else None
        if self.state in (IDLE, READY):
            problem = problem or not_walking
            self.state, self.reason = (IDLE, problem) if problem else (READY, "시작 대기")
            if self.state == READY and stop:
                self._halt(stop)
            elif self.state == READY and start:
                self._run()
        elif self.state == RACE:
            if stop or problem:
                self._halt(stop or problem)
            elif fallen:
                self._fall(resume=True)
            elif i.finished:
                self._halt("목표 랩 완료")
            elif not_walking and i.tilt <= FALL_TILT:
                # 사람이 RC로 힘을 뺐거나 K1 보호가 걸렸다. 다시 일으켜 달리지 않는다.
                self._halt(not_walking)
            elif not all(map(math.isfinite, (i.vx, i.vy, i.wz))):
                self._halt("계획기 출력 오류")
        elif self.state == SAFE_STOP:
            if stop:
                self.reason = stop
            elif start and problem:
                self.reason = f"시작 거부: {problem}"
            elif start and i.tilt > FALL_TILT:
                self._tries = 0
                self._fall(resume=True)
            elif start and i.finished:
                self.reason = "시작 거부: 목표 랩 완료"
            elif start and not_walking:
                self.reason = f"시작 거부: {not_walking}"
            elif start:
                self._run()
        elif self.state in (FALLEN, GETUP):
            # 기립에는 위치추정이 필요 없다. 누워 있는 동안 끊겨도 재개 직전에 다시 본다.
            blocking = problem if problem != "위치추정 신호 없음" else None
            if stop or blocking:
                self._halt(stop or blocking)
            else:
                request = self._get_up(now, i, problem)

        vx, vy, wz = self._limit(i, dt)
        return Output(vx, vy, wz, self.state, self.reason, self._throttle(request, i.mode, now))

    # --- 상태 전환 ---
    def _run(self):
        self.state, self.reason, self._tries = RACE, "주행", 0

    def _halt(self, why):
        self.state, self.reason, self._resume = SAFE_STOP, why, False

    def _fall(self, resume):
        self.state, self.reason, self._resume = FALLEN, "전도", resume
        self._still_since = self._up_since = None

    def _get_up(self, now, i, problem):
        if self.state == FALLEN:
            if not self._held("_still_since", i.gyro < STILL_GYRO, now, STILL_HOLD):
                return "Damping"
            if self._tries >= GETUP_TRIES:
                self._halt("기립 3회 실패, 구난 필요")
                return None
            self._tries += 1
            self.state, self.reason = GETUP, f"기립 {self._tries}회차"
            self._phase, self._phase_t = "ReadyPose", now
        if now - self._phase_t > GETUP_TIMEOUT:
            self._fall(resume=self._resume)
            return "Damping"
        if self._phase == "ReadyPose":
            if i.mode == "ReadyPose" and now - self._phase_t > READY_POSE_TIME:
                self._phase, self._phase_t = "MimicGetUp", now
            return self._phase
        if self._phase == "ZeroPose":
            if i.mode == "ZeroPose" and now - self._phase_t > ROLL_TIME:
                self._phase, self._phase_t = "ReadyPose", now
            return self._phase
        if self._phase == "MimicGetUp":
            if i.mode != "MimicGetUp":
                if now - self._phase_t > REFUSED:
                    self._phase, self._phase_t = "ZeroPose", now
                return self._phase
            self._phase, self._up_since = "wait", None
            return None
        # 기립 동작이 끝나면 K1이 스스로 Velocity로 돌아온다.
        up = i.mode == "Velocity" and i.tilt < UPRIGHT_TILT
        if self._held("_up_since", up, now, STILL_HOLD):
            if problem:
                self._halt(problem)
            elif self._resume:
                self.state, self.reason = RACE, "기립 후 재개"
            else:
                self._halt("기립 완료")
        elif i.mode == "Velocity" and i.tilt > FALL_TILT and now - self._phase_t > 2.0:
            self._fall(resume=self._resume)
        return None

    # --- 보조 ---
    def _held(self, name, condition, now, hold):
        if not condition:
            setattr(self, name, None)
            return False
        if getattr(self, name) is None:
            setattr(self, name, now)
        return now - getattr(self, name) >= hold

    def _limit(self, i, dt):
        if self.state != RACE or i.mode != "Velocity":
            self.vx = 0.0
            return 0.0, 0.0, 0.0
        back = -SIDE_LIMIT if i.vy else 0.0  # 뒤로는 옆걸음을 섞을 때만 간다
        target = min(max(i.vx, back), self.robot["verified_vmax"])
        self.vx = min(max(target, self.vx - self.robot["decel"] * dt), self.vx + self.robot["accel"] * dt)
        limit = self.robot["wz_command_max"]
        return self.vx, min(max(i.vy, -SIDE_LIMIT), SIDE_LIMIT), min(max(i.wz, -limit), limit)

    def _throttle(self, request, mode, now):
        if request is None or request == mode or now - self._requested_at < REQUEST_PERIOD:
            return None
        self._requested_at = now
        return request
