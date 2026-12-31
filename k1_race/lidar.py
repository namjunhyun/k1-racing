"""벨로다인 점구름에서 콘과 상대 로봇을 찾아 추적한다.

바닥 제거 -> 덩어리 묶기 -> 콘/로봇 구분 -> 칼만 추적. 시뮬레이터와 실제 로봇이 같이 쓴다.
"""
import math

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from .planner import MOVING, Obstacle

RANGE = 12.0        # 이 안의 점만 쓴다 [m]
SELF = 0.5          # 로봇 몸에 맞은 점 [m]
ABOVE = 0.2         # 바닥에서 이만큼 솟아야 물체로 본다 [m]
CELL = 0.15         # 덩어리를 묶는 칸 [m]
MIN_POINTS = 5
CONE, ROBOT = 0.2, 0.35   # 반지름 [m]
ROBOT_HEIGHT = 0.9  # 콘(0.7m)보다 이만큼 높으면 로봇이다 [m]
HEAD = 1.1          # 이보다 높은 점은 선 로봇의 머리와 어깨뿐이다 [m]
FALLEN = 0.6        # 넘어진 로봇의 반지름 [m]
LOW = 0.5           # 콘(0.7m)보다 낮고 이보다 낮은 덩어리는 누운 로봇이다 [m]
LOW_BLIND = 2.6     # 넘어진 로봇은 이보다 가까우면 광선이 위로 지나가 안 보인다 [m]
BLIND = 1.8         # 이보다 가까운 콘은 광선이 위로 지나가 안 보일 수 있다 [m]
STOOD_UP = 1.0      # 누운 자리에서 이 안에 새로 나타난 로봇은 일어난 그 로봇이다 [m]
REMEMBER = 15.0     # 가까워서 안 보이는 누운 로봇을 기억하는 시간 [s]
FORGET = 1.0        # 보여야 하는데 안 보이면 지우는 시간 [s]
CONFIRM = 3         # 이만큼 본 것만 내보낸다


def ground_plane(pts):
    """z = a x + b y + c. 앞서 구한 평면 가까이의 점만 남기며 다시 맞춘다.

    ponytail: 12m 안을 평면 하나로 본다. 비탈이 꺾이는 곳은 칸별 바닥 추정으로 바꿔야 한다.
    """
    a = np.column_stack([pts[:, :2], np.ones(len(pts))])
    plane, band = np.array([0.0, 0.0, float(np.percentile(pts[:, 2], 20))]), 0.4
    for _ in range(4):
        near = np.abs(pts[:, 2] - a @ plane) < band
        if near.sum() < 50:
            break
        plane, band = np.linalg.lstsq(a[near], pts[near, 2], rcond=None)[0], 0.15
    return plane


def detect(pts, sensor_xy):
    """세계 좌표 점 -> [(x, y, 반지름)], 물체로 본 점."""
    sensor_xy = np.asarray(sensor_xy, float)
    dist = np.hypot(*(pts[:, :2] - sensor_xy).T)
    pts = pts[(dist > SELF) & (dist < RANGE)]
    if len(pts) < 50:
        return [], pts[:0]
    height = pts[:, 2] - np.column_stack([pts[:, :2], np.ones(len(pts))]) @ ground_plane(pts)
    keep = (height > ABOVE) & (height < 2.0)
    pts, height = pts[keep], height[keep]
    if not len(pts):
        return [], pts
    found, solid = _robots(pts, height, sensor_xy)
    seen = pts
    pts, height = pts[~solid], height[~solid]
    if not len(pts):
        return found, seen
    for mine in _clusters(pts):
        p = pts[mine, :2]
        if mine.sum() < MIN_POINTS:
            continue
        size = float(np.hypot(*np.ptp(p, axis=0)))
        middle = p.mean(0)
        r = ROBOT if height[mine].max() > ROBOT_HEIGHT else CONE
        # 콘 꼭대기까지 보이는 거리에서 낮고 넓으면 누운 로봇이다. 가까워 일부만 보여도 줄이지 않는다.
        if BLIND < math.dist(middle, sensor_xy) < 6.0 and height[mine].max() < LOW and size > 0.65:
            found.append((*middle, FALLEN))
            continue
        away = (middle - sensor_xy) / np.hypot(*(middle - sensor_xy))
        if size > 1.2:  # 벽이나 붙어 선 물체. 하나의 큰 원으로 막아 둔다.
            found.append((*middle, size / 2))
        else:           # 앞면만 보이므로 중심은 평균보다 pi/4 r만큼 뒤에 있다. 콘은 위로 갈수록 좁아 절반이다.
            found.append((*(middle + away * r * math.pi / (8 if r == CONE else 4)), r))
    return found, seen


def _clusters(pts):
    cell = np.floor((pts[:, :2] - pts[:, :2].min(0)) / CELL).astype(int)
    grid = np.zeros(cell.max(0) + 1, bool)
    grid[cell[:, 0], cell[:, 1]] = True
    label = ndimage.label(grid, np.ones((3, 3)))[0][cell[:, 0], cell[:, 1]]
    return [label == k for k in np.unique(label)]


def _robots(pts, height, sensor_xy):
    """선 로봇을 머리로 먼저 떼어 낸다. 팔이나 다리가 옆 로봇, 콘과 붙어 보여도 나뉜다."""
    found, taken = [], np.zeros(len(pts), bool)
    top = np.nonzero(height > HEAD)[0]
    if not len(top):
        return found, taken
    heads = []
    for mine in _clusters(pts[top]):
        p = pts[top[mine], :2]
        if mine.sum() >= MIN_POINTS and np.hypot(*np.ptp(p, axis=0)) < 0.7:
            heads.append(p.mean(0))
    if not heads:
        return found, taken
    dist = np.hypot(*(pts[:, None, :2] - np.array(heads)).transpose(2, 0, 1))
    for k, head in enumerate(heads):
        mine = (dist.argmin(1) == k) & (dist[:, k] < 0.5)
        taken |= mine
        middle = pts[mine & (height > ROBOT_HEIGHT), :2].mean(0)
        away = (middle - sensor_xy) / np.hypot(*(middle - sensor_xy))
        found.append((*(middle + away * 0.2 * math.pi / 4), ROBOT))
    return found, taken


class Tracker:
    """등속 칼만 필터. 가까이서 안 보이는 콘은 기억한다."""

    def __init__(self):
        self.tracks, self.t = [], None

    def update(self, t, found, sensor_xy):
        dt = 0.0 if self.t is None else min(1.0, max(0.0, t - self.t))
        self.t = t
        f = np.eye(4)
        f[0, 2] = f[1, 3] = dt
        for k in self.tracks:
            q = (1.0 if k["r"] == ROBOT else 0.02) ** 2  # 가속도 잡음. 콘은 서 있다.
            g = np.vstack([np.eye(2) * dt * dt / 2, np.eye(2) * dt])
            k["x"], k["P"] = f @ k["x"], f @ k["P"] @ f.T + q * g @ g.T
        left = set(range(len(found)))
        if self.tracks and found:
            cost = np.array([[math.dist(k["x"][:2], z[:2]) for z in found] for k in self.tracks])
            for i, j in zip(*linear_sum_assignment(np.minimum(cost, 1.0))):
                k = self.tracks[i]
                if cost[i, j] < (0.9 if k["r"] == FALLEN and found[j][2] != ROBOT else 0.6):
                    if k["r"] == FALLEN and found[j][2] != ROBOT and math.dist(k["x"][:2], sensor_xy) < LOW_BLIND:
                        k["hits"], k["seen"] = k["hits"] + 1, t  # 가까우면 먼 쪽 일부만 보인다. 그쪽으로 끌려가지 않는다.
                    else:
                        self._correct(k, found[j], t)
                    left.discard(j)
        for j in left:
            x, y, r = found[j]
            moving = 1.0 if r == ROBOT else 1e-4
            if r == ROBOT:  # 누운 자리에서 새 로봇이 나타났으면 그 로봇이 일어난 것이다. 걸어서 지나간 로봇은 이미 추적 중이다.
                down = [k for k in self.tracks if k["r"] == FALLEN and math.dist(k["at"], (x, y)) < STOOD_UP]
                if down:
                    gone = min(down, key=lambda k: math.dist(k["at"], (x, y)))
                    self.tracks = [k for k in self.tracks if k is not gone]
            self.tracks.append({"x": np.array([x, y, 0.0, 0.0]), "P": np.diag([.01, .01, moving, moving]),
                                "r": r, "hits": 1, "seen": t, "at": (x, y), "way": None})
        for k in self.tracks:
            # 가까이서 가려지지 않았는데 사라진 로봇은 넘어진 것이다. 마지막 자리에 있다고 본다.
            if k["r"] == ROBOT and k["hits"] >= CONFIRM and t - k["seen"] > 0.15 and \
                    math.dist(k["at"], sensor_xy) < LOW_BLIND and not self._hidden(k, sensor_xy):
                k["way"] = k["x"][2:] / max(0.3, math.hypot(*k["x"][2:]))
                k["r"], k["x"] = FALLEN, np.array([*k["at"], 0.0, 0.0])
                k["P"] = np.diag([.01, .01, 1e-4, 1e-4])
        self.tracks = [k for k in self.tracks if t - k["seen"] < self._patience(k, sensor_xy)]
        return self.obstacles()

    @staticmethod
    def _correct(k, z, t):
        s = k["P"][:2, :2] + np.eye(2) * 0.05**2
        gain = k["P"][:, :2] @ np.linalg.inv(s)
        k["x"] = k["x"] + gain @ (np.array(z[:2]) - k["x"][:2])
        k["P"] = k["P"] - gain @ k["P"][:2]
        if z[2] == ROBOT and k["r"] < ROBOT:  # 멀리서 머리가 안 보이던 로봇
            k["P"][2:, 2:] += np.eye(2)
        k["way"] = None
        if z[2] == FALLEN and k["r"] == ROBOT:  # 걷던 속도를 버린다. 남겨 두면 트랙이 앞으로 흘러간다.
            k["x"], k["P"] = np.array([*z[:2], 0.0, 0.0]), np.diag([.01, .01, 1e-4, 1e-4])
        k["r"] = ROBOT if z[2] == ROBOT else max(k["r"], z[2])  # 일어난 로봇은 다시 선 로봇이다
        k["hits"], k["seen"], k["at"] = k["hits"] + 1, t, tuple(z[:2])

    def _hidden(self, k, sensor_xy):
        """더 가까운 로봇 뒤에 있는가."""
        rel = k["x"][:2] - sensor_xy
        dist = math.hypot(*rel)
        for o in self.tracks:
            off = o["x"][:2] - sensor_xy
            if o is not k and o["r"] == ROBOT and math.hypot(*off) < dist and float(off @ rel) > 0 and \
                    abs(off[0] * rel[1] - off[1] * rel[0]) / dist < 0.6:
                return True
        return False

    def _patience(self, k, sensor_xy):
        if k["hits"] < CONFIRM:
            return 0.35
        if k["r"] == ROBOT:
            return FORGET
        if math.dist(k["x"][:2], sensor_xy) < (LOW_BLIND if k["r"] > ROBOT else BLIND):
            return REMEMBER if k["r"] > ROBOT else 60.0
        return 5.0 if self._hidden(k, sensor_xy) else FORGET

    def obstacles(self):
        out = []
        for k in self.tracks:
            if k["hits"] >= CONFIRM:
                x, y, vx, vy = map(float, k["x"])
                if k["r"] != ROBOT or math.hypot(vx, vy) < MOVING:
                    vx = vy = 0.0
                if k["way"] is None:
                    out.append(Obstacle(x, y, vx, vy, k["r"]))
                else:  # 앞뒤 어느 쪽으로 넘어졌는지 못 봤다. 양쪽을 다 막는다.
                    out += [Obstacle(*map(float, k["at"] + q * k["way"]), r=0.35) for q in (-0.9, -0.3, 0.3, 0.9)]
        return out
