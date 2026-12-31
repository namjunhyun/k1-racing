"""러버콘으로 레이스 라인을 딴다.

한 바퀴 걸으며 콘의 위치를 모으고(ConeMap), 왼쪽 콘과 오른쪽 콘을 Delaunay 삼각분할로 이어 가운데 선을 만든다
(center). 달릴 때는 보이는 콘을 지도에 맞춰 위치가 밀린 만큼 되돌린다(PoseFix).
"""
import math

import numpy as np
from scipy.spatial import Delaunay

from .mapping import align
from .track import Track, TrackError, build_centerline

SAME = 0.6        # 이보다 가까우면 같은 콘으로 본다 [m]
SIGHTINGS = 10    # 이만큼은 봐야 지도에 남긴다
CONE_MAX = 0.25   # 이보다 큰 것은 로봇이나 벽이다 [m]
MAX_GAP = 6.0     # 양쪽 콘이 이보다 길게 비면 콘으로 만들지 않는다 [m]
SHY = 0.4         # 콘 중심에서 트랙 끝까지 비워 두는 폭. 콘 반지름과 몸이 흔들리는 폭 [m]


def _cones(obstacles):
    return np.array([(o.x, o.y) for o in obstacles if o.r <= CONE_MAX]).reshape(-1, 2)


class ConeMap:
    def __init__(self):
        self.at, self.n = np.zeros((0, 2)), np.zeros(0)

    def add(self, obstacles):
        for p in _cones(obstacles):
            dist = np.hypot(*(self.at - p).T)
            if len(dist) and dist.min() < SAME:
                i = int(dist.argmin())
                self.n[i] += 1
                self.at[i] += (p - self.at[i]) / self.n[i]
            else:
                self.at, self.n = np.vstack([self.at, p]), np.append(self.n, 1)

    def cones(self):
        return self.at[self.n >= SIGHTINGS]


def center(walked, cones):
    """걸은 길과 콘 -> (가운데 선, 왼쪽 폭, 오른쪽 폭). 걸은 길은 순서와 좌우를 정하는 데만 쓴다."""
    line = build_centerline(walked)
    cones = np.asarray(cones, float).reshape(-1, 2)
    if len(cones) < 6:
        raise TrackError(f"콘을 {len(cones)}개만 찾았습니다")
    edges = {tuple(sorted((t[i], t[i - 1]))) for t in Delaunay(cones).simplices for i in range(3)}
    for _ in range(2):  # 비뚤게 걸었어도 한 번 더 하면 가운데로 모인다
        ref = Track.new(line)
        s, d = np.array([ref.project(p) for p in cones]).T
        # 바로 마주 보는 콘끼리만 잇는다. 같은 쪽 콘이나 트랙 건너편 콘은 쓰지 않는다.
        mids = [ref.project((cones[a] + cones[b]) / 2) for a, b in edges
                if d[a] * d[b] < 0 and abs(ref.delta(s[a], s[b])) < 3 and max(abs(d[a]), abs(d[b])) < 5]
        at, off = np.array(sorted(mids)).reshape(-1, 2).T
        gap = np.diff(np.append(at, at[0] + ref.length)).max() if len(at) else ref.length
        if gap > MAX_GAP:
            raise TrackError(f"양쪽 콘이 {gap:.0f}m 동안 보이지 않았습니다")
        grid = np.arange(0, ref.length, 0.25)
        line = build_centerline(ref.to_xy(grid, np.interp(grid, at, off, period=ref.length)))
    d = np.array([Track.new(line).project(p)[1] for p in cones])
    d = d[np.abs(d) < 5]
    # ponytail: 폭은 트랙 전체에서 하나다. 폭이 크게 변하는 트랙이면 가장 좁은 곳에 맞춰진다.
    return line, *(float(np.quantile(np.abs(q), 0.1)) - SHY for q in (d[d > 0], d[d < 0]))


class PoseFix:
    """위치추정이 밀린 만큼을 콘으로 되돌린다.

    ponytail: 가장 가까운 콘끼리 짝짓는다. 콘 간격의 절반(약 0.9m)보다 크게 어긋나면 한 칸 밀려 맞을 수 있다.
    """

    def __init__(self, cones):
        self.map = np.asarray(cones, float).reshape(-1, 2)
        self.rot, self.move = np.eye(2), np.zeros(2)

    def update(self, obstacles, gain=0.1):
        seen = _cones(obstacles)
        if len(self.map) < 4 or len(seen) < 4:
            return
        now = seen @ self.rot.T + self.move
        dist = np.hypot(*(now[:, None] - self.map).transpose(2, 0, 1))
        ok = dist.min(1) < 0.9
        if ok.sum() < 4 or ok.mean() < 0.6:
            return
        rot, move = align(now[ok], self.map[dist.argmin(1)[ok]])
        turn, mid = math.atan2(rot[1, 0], rot[0, 0]), now[ok].mean(0)
        shift = rot @ mid + move - mid
        if abs(turn) > 0.3:
            return
        c, s = math.cos(gain * turn), math.sin(gain * turn)
        step = np.array([[c, -s], [s, c]])
        self.move = step @ (self.move - mid) + mid + gain * shift
        self.rot = step @ self.rot

    def pose(self, x, y, yaw):
        return *map(float, self.rot @ (x, y) + self.move), yaw + math.atan2(self.rot[1, 0], self.rot[0, 0])

    def turn(self, vx, vy):
        return map(float, self.rot @ (vx, vy))
