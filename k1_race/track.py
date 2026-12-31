"""트랙, 구간, 좌표 변환, 저장, 랩 계수.

s: 기준 경로를 따라 출발선부터 잰 거리[m]. d: 옆으로 벗어난 거리[m], 왼쪽이 +.
구간 경계는 좌표(start_xy)로 저장하므로 기준 경로를 다시 만들어도 밀리지 않는다.
"""
import json
import math
import os
import time
from pathlib import Path

import numpy as np

SPACING = 0.25
MAX_SECTOR_SHIFT = 1.0
# 이름: (기본값, 최소, 최대). v_max 최대는 검증된 속도, d_offset은 트랙 폭으로 다시 제한한다.
SPEED_PARAMS = {
    "v_max": (0.5, 0.0, None),
    "lookahead": (1.5, 0.5, 5.0),
    "d_offset": (0.0, None, None),
    "clearance": (0.5, 0.3, 1.5),
}
ADVANTAGE = (0.3, 0.1, 1.0)
SIDES = ("auto", "left", "right")


class TrackError(ValueError):
    pass


def _number(value, name, lo=None, hi=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise TrackError(f"{name}: 숫자가 아닙니다")
    if (lo is not None and value < lo) or (hi is not None and value > hi):
        raise TrackError(f"{name}: {value}은(는) 범위 {lo}~{hi} 밖입니다")
    return float(value)


def _points(value, name):
    try:
        pts = np.array(value, dtype=float)
    except (TypeError, ValueError):
        raise TrackError(f"{name}: 좌표 목록이 아닙니다") from None
    if pts.ndim != 2 or pts.shape[1] != 2 or not 4 <= len(pts) <= 20000:
        raise TrackError(f"{name}: [x, y] 점이 4~20000개 필요합니다")
    if not np.isfinite(pts).all():
        raise TrackError(f"{name}: 유한하지 않은 좌표가 있습니다")
    return pts


def _drop_repeats(pts):
    keep = np.hypot(*np.diff(pts, axis=0, append=pts[:1]).T) > 1e-6
    return pts[keep]


def build_centerline(points, smooth_m=1.0):
    """걸으며 기록한 점들을 닫힌 등간격 경로로 바꾼다. 첫 점이 출발선이다."""
    pts = _points(points, "기록")
    gaps = np.hypot(*np.diff(pts, axis=0).T)
    gap = float(np.hypot(*(pts[0] - pts[-1])))
    if gaps.sum() < 5.0:
        raise TrackError("기록: 한 바퀴가 5m보다 짧습니다")
    if gap > 3.0:
        raise TrackError(f"기록: 끝점이 출발점에서 {gap:.1f}m 떨어져 있습니다. 한 바퀴를 마저 도세요")
    pts = _drop_repeats(pts)
    closed = np.vstack([pts, pts[:1]])
    s = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(closed, axis=0).T))])
    n = max(8, round(s[-1] / SPACING))
    grid = np.linspace(0, s[-1], n, endpoint=False)
    out = np.column_stack([np.interp(grid, s, closed[:, i]) for i in (0, 1)])
    half = min(round(smooth_m / SPACING), n // 4)
    kernel = np.hanning(2 * half + 3)[1:-1]
    kernel /= kernel.sum()
    padded = np.vstack([out[-half:], out, out[:half]]) if half else out
    return np.column_stack([np.convolve(padded[:, i], kernel, "valid") for i in (0, 1)])


class Track:
    def __init__(self, centerline, width_left, width_right, speed_sectors, overtake_sectors, origin=None, cones=()):
        self.points = centerline
        self.cones = [list(map(float, c)) for c in cones]  # 위치를 바로잡는 데 쓰는 콘 지도
        self.width_left, self.width_right = width_left, width_right
        self.origin = origin or {"lat": 0.0, "lon": 0.0, "alt": 0.0}
        self._seg = np.roll(centerline, -1, axis=0) - centerline
        self._len = np.hypot(*self._seg.T)
        self._s = np.concatenate([[0], np.cumsum(self._len)])
        self.length = float(self._s[-1])
        yaw = np.arctan2(self._seg[:, 1], self._seg[:, 0])
        # 꼭짓점 방향은 앞뒤 선분의 평균. 선분 안에서는 보간한다.
        before = np.roll(yaw, 1)
        node = before + 0.5 * _wrap(yaw - before)
        self._yaw = np.unwrap(np.append(node, node[0]))
        self.speed_sectors = self._sorted(speed_sectors)
        self.overtake_sectors = self._sorted(overtake_sectors)

    # --- 좌표 ---
    def project(self, xy, s_hint=None):
        """가장 가까운 기준 경로 위치. s_hint를 주면 그 근처를 먼저 본다."""
        rel = np.asarray(xy, float) - self.points
        t = np.clip((rel * self._seg).sum(1) / self._len**2, 0, 1)
        off = rel - t[:, None] * self._seg
        dist = np.hypot(*off.T)
        i = int(dist.argmin())
        if s_hint is not None:
            near = np.abs(self.delta(self._s[:-1], s_hint)) < 5.0
            j = int(np.where(near, dist, np.inf).argmin())
            if dist[j] <= max(self.width_left, self.width_right) + 1.0:
                i = j
        cross = self._seg[i, 0] * rel[i, 1] - self._seg[i, 1] * rel[i, 0]
        s = (self._s[i] + t[i] * self._len[i]) % self.length
        return float(s), float(math.copysign(dist[i], cross))

    def delta(self, a, b):
        """a - b를 닫힌 트랙에서 가장 짧은 방향으로."""
        return (np.asarray(a) - b + self.length / 2) % self.length - self.length / 2

    def _interp(self, s, values):
        return np.interp(np.asarray(s) % self.length, self._s, values)

    def heading(self, s):
        return self._interp(s, self._yaw)

    def curvature(self, s):
        h = 0.5
        return _wrap(self.heading(np.asarray(s) + h) - self.heading(np.asarray(s) - h)) / (2 * h)

    def to_xy(self, s, d=0.0):
        ring = np.vstack([self.points, self.points[:1]])
        yaw = self.heading(s)
        x = self._interp(s, ring[:, 0]) - np.sin(yaw) * d
        y = self._interp(s, ring[:, 1]) + np.cos(yaw) * d
        return np.stack([x, y], axis=-1)

    # --- 구간 ---
    def _sorted(self, sectors):
        out = [dict(sec, start_s=self.project(sec["start_xy"])[0]) for sec in sectors]
        return sorted(out, key=lambda sec: sec["start_s"])

    @staticmethod
    def _find(sectors, s):
        # 첫 경계보다 앞이면 출발선을 넘어 이어진 마지막 구간이다.
        return next((sec for sec in reversed(sectors) if sec["start_s"] <= s), sectors[-1])

    def speed_sector(self, s):
        return self._find(self.speed_sectors, s % self.length)

    def overtake_sector(self, s):
        return self._find(self.overtake_sectors, s % self.length)

    # --- 저장 ---
    @classmethod
    def from_dict(cls, data, verified_vmax):
        if not isinstance(data, dict) or data.get("version") != 1:
            raise TrackError("version 1 트랙 파일이 아닙니다")
        pts = _drop_repeats(_points(data.get("centerline"), "centerline"))
        if len(pts) < 4:
            raise TrackError("centerline: 서로 다른 점이 4개 이상 필요합니다")
        left = _number(data.get("width_left"), "width_left", 0.3, 20)
        right = _number(data.get("width_right"), "width_right", 0.3, 20)
        origin = data.get("origin")
        if not isinstance(origin, dict):
            raise TrackError("origin이 없습니다")
        origin = {k: _number(origin.get(k), f"origin.{k}") for k in ("lat", "lon", "alt")}

        def rows(key):
            value = data.get(key)
            if not isinstance(value, list) or not 1 <= len(value) <= 200:
                raise TrackError(f"{key}: 구간이 1~200개 필요합니다")
            for i, row in enumerate(value):
                if not isinstance(row, dict):
                    raise TrackError(f"{key}[{i}]: 형식이 잘못됐습니다")
                xy = row.get("start_xy")
                if not isinstance(xy, list) or len(xy) != 2:
                    raise TrackError(f"{key}[{i}].start_xy: [x, y]가 필요합니다")
                yield f"{key}[{i}]", row, [_number(v, f"{key}[{i}].start_xy") for v in xy]

        speed = []
        for name, row, xy in rows("speed_sectors"):
            sec = {"start_xy": xy}
            for key, (_, lo, hi) in SPEED_PARAMS.items():
                if key == "v_max":
                    hi = verified_vmax
                elif key == "d_offset":
                    lo, hi = -right, left
                sec[key] = _number(row.get(key), f"{name}.{key}", lo, hi)
            speed.append(sec)
        overtake = []
        for name, row, xy in rows("overtake_sectors"):
            if not isinstance(row.get("allow"), bool):
                raise TrackError(f"{name}.allow: true 또는 false여야 합니다")
            if row.get("side") not in SIDES:
                raise TrackError(f"{name}.side: auto, left, right 중 하나여야 합니다")
            overtake.append({
                "start_xy": xy, "allow": row["allow"], "side": row["side"],
                "min_advantage": _number(row.get("min_advantage"), f"{name}.min_advantage", *ADVANTAGE[1:]),
            })
        cones = data.get("cones", [])
        if not isinstance(cones, list) or len(cones) > 2000 or \
                any(not isinstance(c, list) or len(c) != 2 for c in cones):
            raise TrackError("cones: [x, y] 목록이 필요합니다")
        cones = [[_number(v, "cones") for v in c] for c in cones]
        track = cls(pts, left, right, speed, overtake, origin, cones)
        if track.length < 5.0:
            raise TrackError("centerline: 한 바퀴가 5m보다 짧습니다")
        for sec in track.speed_sectors + track.overtake_sectors:
            off = abs(track.project(sec["start_xy"])[1])
            if off > MAX_SECTOR_SHIFT:
                raise TrackError(f"구간 경계 {sec['start_xy']}가 경로에서 {off:.1f}m 떨어져 있습니다. 다시 지정하세요")
        return track

    def to_dict(self):
        def clean(sectors):
            return [{k: v for k, v in sec.items() if k != "start_s"} for sec in sectors]
        return {
            "version": 1, "origin": self.origin, "centerline": self.points.round(4).tolist(),
            "width_left": self.width_left, "width_right": self.width_right,
            "speed_sectors": clean(self.speed_sectors), "overtake_sectors": clean(self.overtake_sectors),
            "cones": [[round(v, 3) for v in c] for c in self.cones],
        }

    @classmethod
    def new(cls, centerline, width_left=1.5, width_right=1.5):
        start = [float(v) for v in centerline[0]]
        speed = {"start_xy": start, **{k: v[0] for k, v in SPEED_PARAMS.items()}}
        over = {"start_xy": start, "allow": False, "side": "auto", "min_advantage": ADVANTAGE[0]}
        return cls(np.asarray(centerline, float), width_left, width_right, [speed], [over])

    def with_centerline(self, centerline):
        """구간 설정을 새 경로로 옮긴다. 1m 넘게 떨어진 경계는 버리고 목록으로 돌려준다."""
        fresh = Track.new(centerline, self.width_left, self.width_right)
        kept, dropped = [], []
        for sectors, default in ((self.speed_sectors, fresh.speed_sectors),
                                 (self.overtake_sectors, fresh.overtake_sectors)):
            good = [sec for sec in sectors if abs(fresh.project(sec["start_xy"])[1]) <= MAX_SECTOR_SHIFT]
            dropped += [sec for sec in sectors if sec not in good]
            kept.append(good or default)
        return Track(fresh.points, self.width_left, self.width_right, *kept, self.origin, self.cones), dropped

    @classmethod
    def load(cls, path, verified_vmax):
        def reject(token):
            raise TrackError(f"JSON에 {token} 값이 있습니다")
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=reject)
        except json.JSONDecodeError as exc:
            raise TrackError(f"JSON을 읽을 수 없습니다: {exc}") from None
        return cls.from_dict(data, verified_vmax)

    def save(self, path):
        """이전 파일을 backups/에 남기고 한 번에 바꿔치기한다."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            backups = path.parent / "backups"
            backups.mkdir(exist_ok=True)
            stamp = f"{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 10**9:09d}"
            (backups / f"{path.stem}-{stamp}.json").write_bytes(path.read_bytes())
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=1, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)


def _wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


class LapCounter:
    """누적 진행 거리로 센다. 출발선에서 앞뒤로 흔들려도 두 번 세지 않는다."""

    def __init__(self, length):
        self.length = length
        self.laps, self.times = 0, []
        self._last = self._total = self._mark = None

    def update(self, s, now):
        if self._last is None:
            # 출발선 뒤에 섰으면 음수에서 시작해, 선을 처음 넘을 때는 랩으로 세지 않는다.
            self._total = s if s < self.length / 2 else s - self.length
            self._mark = now
        else:
            self._total += (s - self._last + self.length / 2) % self.length - self.length / 2
        self._last = s
        while self._total >= (self.laps + 1) * self.length:
            self.laps += 1
            self.times.append(now - self._mark)
            self._mark = now
        return self.laps
