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
BLIND = 1.8         # 이보다 가까운 콘은 광선이 위로 지나가 안 보일 수 있다 [m]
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
    cell = np.floor((pts[:, :2] - pts[:, :2].min(0)) / CELL).astype(int)
    grid = np.zeros(cell.max(0) + 1, bool)
    grid[cell[:, 0], cell[:, 1]] = True
    label = ndimage.label(grid, np.ones((3, 3)))[0][cell[:, 0], cell[:, 1]]
    found = []
    for k in np.unique(label):
        mine = label == k
        p = pts[mine, :2]
        if mine.sum() < MIN_POINTS:
            continue
        size = float(np.hypot(*np.ptp(p, axis=0)))
        r = ROBOT if height[mine].max() > ROBOT_HEIGHT else CONE
        middle = p.mean(0)
        away = (middle - sensor_xy) / np.hypot(*(middle - sensor_xy))
        if size > 1.2:  # 벽이나 붙어 선 물체. 하나의 큰 원으로 막아 둔다.
            found.append((*middle, size / 2))
        else:           # 앞면만 보이므로 중심은 평균보다 pi/4 r만큼 뒤에 있다.
            found.append((*(middle + away * r * math.pi / 4), r))
    return found, pts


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
            for i, j in zip(*linear_sum_assignment(np.minimum(cost, 0.7))):
                if cost[i, j] < 0.6:
                    self._correct(self.tracks[i], found[j], t)
                    left.discard(j)
        for j in left:
            x, y, r = found[j]
            moving = 1.0 if r == ROBOT else 1e-4
            self.tracks.append({"x": np.array([x, y, 0.0, 0.0]), "P": np.diag([.01, .01, moving, moving]),
                                "r": r, "hits": 1, "seen": t})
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
        k["r"] = max(k["r"], z[2])
        k["hits"], k["seen"] = k["hits"] + 1, t

    def _patience(self, k, sensor_xy):
        if k["hits"] < CONFIRM:
            return 0.35
        if k["r"] == ROBOT:
            return FORGET
        rel = k["x"][:2] - sensor_xy
        dist = math.hypot(*rel)
        if dist < BLIND:
            return 60.0
        for o in self.tracks:  # 로봇 뒤에 가린 콘
            off = o["x"][:2] - sensor_xy
            if o["r"] == ROBOT and math.hypot(*off) < dist and float(off @ rel) > 0 and \
                    abs(off[0] * rel[1] - off[1] * rel[0]) / dist < 0.6:
                return 5.0
        return FORGET

    def obstacles(self):
        out = []
        for k in self.tracks:
            if k["hits"] >= CONFIRM:
                x, y, vx, vy = map(float, k["x"])
                if k["r"] != ROBOT or math.hypot(vx, vy) < MOVING:
                    vx = vy = 0.0
                out.append(Obstacle(x, y, vx, vy, k["r"]))
        return out
