"""GPS, IMU, 명령 속도를 합쳐 트랙 좌표계의 위치를 추정한다. ROS를 모르는 순수 계산이다.

GPS 사이는 명령 속도와 IMU 방향으로 이어 가고, GPS가 오면 측정한 시각의 추정값과 비교해 조금씩 당긴다.

한계: 방향은 IMU 값에 고정 보정값을 더한 것뿐이다. 실물에서는 출발 전에 방향을 맞춰야 하고,
오래 달리면 IMU 방향이 흐르므로 라이다 측위(FAST-LIO2)로 바꾸거나 보완해야 한다.
"""
import math
from collections import deque
from dataclasses import dataclass

GPS_GAIN = 0.2       # GPS 한 번에 당기는 비율
SPEED_SCALE = 0.9    # 명령 속도 대비 실제 속도. MuJoCo에서 잰 값. 실물에서 다시 잰다.
SPEED_LAG = 0.4      # 명령을 따라가는 지연 [s]
GPS_TIMEOUT = 1.0    # [s]
IMU_TIMEOUT = 0.2
CMD_TIMEOUT = 1.0
MAX_DELAY = 1.0      # GPS가 이보다 늦게 왔다고 하면 믿지 않고 이 값으로 자른다


@dataclass
class Pose:
    x: float
    y: float
    yaw: float
    vx: float
    vy: float
    wz: float


class Localizer:
    """시각은 모두 뒤로 가지 않는 시계의 초 단위다."""

    def __init__(self, yaw_offset=0.0):
        self.yaw_offset = yaw_offset
        self.x = self.y = None
        self.yaw = self.wz = self.vx = self.vy = 0.0
        self.cmd = (0.0, 0.0)
        self.gps_at = self.imu_at = self.cmd_at = -math.inf
        self._t = None
        self._past = deque(maxlen=60)  # (시각, x, y)

    def command(self, now, vx, vy):
        if math.isfinite(vx) and math.isfinite(vy):
            self.cmd, self.cmd_at = (vx, vy), now

    def imu(self, now, yaw, wz):
        if math.isfinite(yaw) and math.isfinite(wz):
            self.yaw, self.wz, self.imu_at = yaw + self.yaw_offset, wz, now

    def gps(self, now, x, y, delay=0.0):
        """delay는 측정한 뒤 도착할 때까지 걸린 시간."""
        if not (math.isfinite(x) and math.isfinite(y)):
            return
        fresh = self.x is None or now - self.gps_at > GPS_TIMEOUT
        self.gps_at = now
        if fresh:  # 처음이거나 오래 끊겼으면 새로 잡는다
            self.x, self.y = x, y
            self._past.clear()
            return
        measured = now - min(max(delay, 0.0), MAX_DELAY)
        _, px, py = min(self._past, key=lambda p: abs(p[0] - measured), default=(0.0, self.x, self.y))
        dx, dy = GPS_GAIN * (x - px), GPS_GAIN * (y - py)
        self.x, self.y = self.x + dx, self.y + dy
        self._past = deque(((t, a + dx, b + dy) for t, a, b in self._past), maxlen=60)

    def step(self, now):
        """지금 위치. GPS나 IMU가 끊겼으면 None이고, 그러면 감독기가 안전정지한다."""
        dt = 0.0 if self._t is None else min(0.2, max(0.0, now - self._t))
        self._t = now
        if self.x is None or now - self.gps_at > GPS_TIMEOUT or now - self.imu_at > IMU_TIMEOUT:
            self.vx = self.vy = 0.0
            return None
        cx, cy = self.cmd if now - self.cmd_at < CMD_TIMEOUT else (0.0, 0.0)
        k = 1 - math.exp(-dt / SPEED_LAG)
        self.vx += k * (SPEED_SCALE * cx - self.vx)
        self.vy += k * (SPEED_SCALE * cy - self.vy)
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.x += (c * self.vx - s * self.vy) * dt
        self.y += (s * self.vx + c * self.vy) * dt
        self._past.append((now, self.x, self.y))
        return Pose(self.x, self.y, self.yaw, self.vx, self.vy, self.wz)
