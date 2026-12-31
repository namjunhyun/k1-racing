"""떼 지어 달리는 상대 로봇의 판단. MuJoCo 경주(field.py)와 Isaac 경주(training/kros_isaac.py)가 같이 쓴다."""
import numpy as np

LANES, ROW = (0.0, 1.2, -1.2), 1.5   # 출발 격자의 줄 위치와 앞뒤 간격 [m]
LATERAL = 0.8                        # 굽은 길에서 상대가 내는 원심 가속 [m/s^2]
WIDE, LONG = 0.75, 1.2               # 상대끼리 지키는 옆, 앞뒤 간격 [m]
SPEED = (2.0, 3.0)                   # 상대마다 다른 최고 속도의 범위 [m/s]
DOWN_FOR = 12.0                      # 넘어진 상대가 누워 있는 시간 [s]


class Pack:
    """상대 로봇들. 앞이 막히면 줄이고, 옆이 비면 옮겨서 지나간다."""

    def __init__(self, track, grid, rng, speed=SPEED, fall_rate=0.003):
        self.track, self.rng, self.fall_rate = track, rng, fall_rate
        n = len(grid)
        self.s, self.d = np.array(grid, float).reshape(n, 2).T.copy()
        self.v, self.lane = np.zeros(n), self.d.copy()
        self.want = np.array([rng.uniform(*speed) for _ in range(n)])
        self.delay = np.array([rng.uniform(0, 1) for _ in range(n)])
        self.down = np.zeros(n)  # 일어날 때까지 남은 시간
        self.falls = 0
        at = np.arange(0, track.length, 0.5)  # 굽은 곳은 미리 줄이고 직선에서는 최고 속도로 달린다
        bend = np.abs(track.curvature(at + np.arange(0, 2.1, 0.5)[:, None])).max(0)
        self._at, self._corner = at, np.sqrt(LATERAL / np.maximum(bend, 1e-3))

    def step(self, dt, our_s, our_d, our_v):
        """our_*: 우리 로봇. 상대는 우리도 똑같이 피한다."""
        self.delay -= dt
        self.down = np.maximum(0, self.down - dt)
        s, d = np.append(self.s, our_s), np.append(self.d, our_d)
        v = np.append(self.v, our_v)
        for i in self.rng.sample(range(len(self.s)), len(self.s)):
            if self.down[i] > 0 or self.delay[i] > 0:
                self.v[i] = v[i] = 0
                continue
            if self.rng.random() < self.fall_rate * dt:
                self.down[i], self.v[i], v[i] = DOWN_FOR, 0, 0
                # 발은 제자리에 있고 몸이 넘어간다. 걷다 넘어지면 대개 앞쪽이다.
                self.s[i] += 0.6 if self.rng.random() < 0.75 else -0.6
                s[i] = self.s[i]
                self.falls += 1
                continue
            gap = self.track.delta(s, s[i])
            gap[i] = np.inf
            side = np.abs(d - d[i])
            ahead = (gap > 0) & (side < WIDE)
            want = min(self.want[i], float(np.interp(s[i] % self.track.length, self._at, self._corner)))
            limit = np.where(ahead, np.maximum(0, v + 0.8 * (gap - LONG)), np.inf).min()
            if limit < want - 0.05:  # 막혔다. 앞이 가장 멀리 빈 줄로 옮긴다.
                edge = self.track.width_left - 0.3

                def room(q):
                    block = (gap > -LONG) & (np.abs(d - q) < WIDE)
                    return gap[block].min() if block.any() else 9.0
                best = max(np.arange(-edge, edge + 0.01, 0.3), key=lambda q: min(room(q), 5) - 0.3 * abs(q - d[i]))
                if room(best) > room(d[i]) + 0.3:
                    self.lane[i] = best
            to = d[i] + np.clip(self.lane[i] - d[i], -0.3 * dt, 0.3 * dt)
            if not ((np.abs(gap) < LONG) & (np.abs(d - to) < WIDE) & (np.abs(d - to) < side)).any():
                self.d[i] = d[i] = to
            self.v[i] += np.clip(min(want, limit) - self.v[i], -1.5 * dt, 1.0 * dt)
            v[i] = self.v[i]
            self.s[i] += self.v[i] * dt
            s[i] = self.s[i]
