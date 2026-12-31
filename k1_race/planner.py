"""기준 경로 추종, 장애물 회피, 따라가기, 추월.

옆 치우침이 다른 후보 경로를 만들고, 각 후보가 어디까지 비어 있는지 잰다.
속도는 항상 그 빈 거리 안에서 멈출 수 있는 값으로 제한한다. 고른 길은 MPC가 따라간다.
"""
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import lsq_linear

from .mpc import MPC
from .track import Track

MOVING = 0.15        # 이보다 빠르면 움직이는 로봇으로 본다 [m/s]
HARD_MARGIN = 0.05   # 어떤 경우에도 침범하지 않는 여유 [m]
STEP = 0.2           # 경로 점 간격 [m]
LATERAL_ACCEL = 1.0  # [m/s^2]
FOLLOW_GAP = 1.2     # 몸통 사이 목표 간격 [m]
TIGHT_GAP = 0.6      # 추월할 틈을 기다릴 때의 몸통 사이 간격 [m]
LAG = 0.45           # 속도를 줄이라고 한 뒤 실제로 줄기까지 [s]. MuJoCo 급정지에서 잰 값
RIVAL_BRAKE = 4.0    # 앞 로봇이 넘어지거나 급히 설 때의 감속 [m/s^2]
SWAY = 0.15          # 옆 로봇에 밀릴 때 트랙 끝 쪽으로 더 나가도 되는 폭 [m]
PASS_MARGIN = 1.5    # 추월 후 앞서야 하는 거리 [m]
SIDESTEP = 0.2       # 막혔을 때 옆걸음 속도 [m/s]
WIGGLE = 0.3, 24     # 옆걸음에 섞는 앞뒤 속도 [m/s]와 바꾸는 주기 [번]. 제자리에서 옆으로만 시키면 발을 안 떼는 정책이 있다
SIDESTEP_MAX = 0.45  # 경사에서는 0.3 이하의 옆걸음이 제자리걸음이 된다. 이 값까지 조금씩 키운다 [m/s]
MIN_CLEARANCE = 0.3  # 구간에서 정한 여유로 길이 없을 때 쓰는 최소 여유 [m]
SQUEEZE_SPEED = 0.3  # 그때의 속도 상한 [m/s]
COMMIT_GAP = 4.0     # 이보다 가까운 정지 장애물 앞에서는 피하는 쪽을 바꾸지 않는다 [m]
LINE_MAX = 0.6       # 레이스 라인이 가운데에서 벗어나는 최대 폭 [m]
LINE_EDGE = 0.4      # 레이스 라인에서 몸통과 트랙 끝 사이에 남기는 폭 [m]


def racing_line(track, body):
    """덜 꺾이는 길(최소 곡률). 가운데 선의 각 점에서 옆으로 옮길 거리와 그 길의 곡률."""
    room = min(LINE_MAX, min(track.width_left, track.width_right) - body - LINE_EDGE)
    p, n = track.points, len(track.points)
    if room <= 0.05:
        return np.zeros(n), track.curvature(track._s[:-1])
    yaw = track.heading(track._s[:-1])
    out = np.column_stack([-np.sin(yaw), np.cos(yaw)])
    # 옆으로 옮길 거리는 1.5m 간격 점에서만 정하고 사이는 매끄럽게 잇는다. 점마다 정하면 끝에 닿는 곳이 꺾인다.
    m = max(6, round(track.length / 1.5))
    u = np.abs((np.arange(n)[:, None] / n * m - np.arange(m) + m / 2) % m - m / 2)
    mix = np.where(u < 1, 2 / 3 - u**2 + u**3 / 2, np.maximum(0, 2 - u) ** 3 / 6)  # 3차 B-스플라인

    def bend(a):
        return np.roll(a, -1, 0) - 2 * a + np.roll(a, 1, 0)
    q = mix @ lsq_linear(np.vstack([bend(out[:, k:k + 1] * mix) for k in (0, 1)]), -bend(p).T.ravel(), (-room, room)).x
    line = Track.new(p + q[:, None] * out)
    return q, line.curvature(line._s[:-1])


@dataclass
class Obstacle:
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    r: float = 0.2

    @property
    def speed(self):
        return math.hypot(self.vx, self.vy)


@dataclass
class Plan:
    vx: float
    wz: float
    mode: str                 # track | avoid | follow | overtake | sidestep | blocked
    path: list = field(default_factory=list)
    d_target: float = 0.0
    s: float = 0.0
    d: float = 0.0
    vy: float = 0.0
    guide: list = field(default_factory=list)  # 격자 계획기가 고른 길. path는 MPC가 예측한 궤적


class Planner:
    def __init__(self, track, robot):
        self.track, self.robot = track, robot
        self._yaw_v, self._yaw_w = np.array(robot["yaw_capacity"], float).T
        self.mpc = MPC(robot)
        # 굽은 곳이 속도를 줄일 때만 레이스 라인을 쓴다. 느리게 달릴 때는 가운데가 안전하다.
        bend = track.curvature(track._s[:-1])
        line = np.zeros(len(bend))
        fast = min(robot["verified_vmax"], max(sec["v_max"] for sec in track.speed_sectors))
        if self._bend_speed(np.abs(bend).max() + 1e-6) < fast:
            line, bend = racing_line(track, robot["body_radius"])
        self._line, self._bend = np.append(line, line[0]), np.append(bend, bend[0])
        self.reset()

    def reset(self):
        self._s = None
        self._target = None
        self._passing = False
        self._slide = None  # 하고 있는 옆걸음의 목표 자리
        self._push = SIDESTEP
        self._steps = 0
        self._w = 0.0
        self.mpc.reset()

    def plan(self, x, y, yaw, v, obstacles, w=0.0):
        tr, body = self.track, self.robot["body_radius"]
        s, d = tr.project((x, y), self._s)
        self._s = s
        sec, over = tr.speed_sector(s), tr.overtake_sector(s)
        v = max(0.0, v)
        self._w += 0.2 * (w - self._w)  # 걸음마다 몸이 흔들리는 것을 걸러낸다
        horizon = float(np.clip(4.0 * v, 5.0, 10.0))
        horizon = min(horizon, tr.length * 0.45)
        ds = np.arange(0.0, horizon + STEP / 2, STEP)
        s_path = s + ds
        cap = self._speed_cap(s, s_path, ds, sec)
        # 후보는 모두 레이스 라인과 나란하다. 옆 위치 d_t는 로봇이 있는 곳(s)에서 잰 값이다.
        line = tr._interp(s_path, self._line)
        lo, hi = min(0.0, body - tr.width_right), max(0.0, tr.width_left - body)
        base = float(np.clip(sec["d_offset"] + line[0], lo, hi))
        last = None if self._target is None else self._target + line[0]

        obs = []
        for o in obstacles:
            os_, od = tr.project((o.x, o.y))
            gap = float(tr.delta(os_, s))
            # 콘은 트랙 양쪽 경계에 놓인다. 경계 콘은 피할 물체가 아니라 후보 경로의 폭으로 이미 지킨다.
            edge = (tr.width_left if od > 0 else tr.width_right) + (0.5 * o.r if o.r < 0.3 else o.r)
            if abs(od) > edge or not -3.0 < gap < horizon + 1.0:
                continue
            obs.append((o, gap, od))

        # K1은 걸음을 떼는 데 시간이 걸린다. 옆걸음을 시작했으면 자리까지 끝내고 다시 판단한다.
        if self._slide is not None:
            step = self._sidestep(s, d, yaw, [self._slide], obs) if v < 0.3 else None
            if step:
                return step
            self._slide, self._push = None, SIDESTEP
            self.mpc.reset()

        # 앞에서 같은 방향으로 가는 가장 가까운 로봇
        lead = None
        for o, gap, od in obs:
            along = o.vx * math.cos(tr.heading(s + gap)) + o.vy * math.sin(tr.heading(s + gap))
            if o.speed > MOVING and along > 0 and gap > -PASS_MARGIN and (lead is None or gap < lead[1]):
                lead = (o, gap, od, along)
        overtaking = lead is not None and self._may_pass(s, cap, over, lead)
        self._passing = overtaking
        following = False
        if lead and not overtaking and lead[1] > 0:
            free = lead[1] - lead[0].r - body
            limit = max(0.0, lead[3] + 0.6 * (free - FOLLOW_GAP))
            following = limit < cap
            cap = min(cap, limit)

        # 좁은 틈은 주변 로봇보다 조금만 빠르게 지난다. 옆에 멈춘 것이 있으면 기어간다.
        squeeze = SQUEEZE_SPEED + min((o.speed if o.speed > MOVING else 0.0 for o, gap, _ in obs
                                       if -0.5 < gap < 3.0), default=0.0)
        targets = self._targets(base, over, lead if overtaking else None, body)
        wanted = cap
        for clearance in (sec["clearance"], MIN_CLEARANCE):
            best = None
            for d_t in targets:
                for blend in (max(2.0, 2.0 * v), 1.2):
                    w = np.clip(ds / blend, 0, 1)
                    lateral = d + (np.clip(d_t + line - line[0], lo, hi) - d) * (w * w * (3 - 2 * w))
                    pts = tr.to_xy(s_path, lateral)
                    free, block = self._free_length(pts, ds, max(wanted, 0.3), obs, clearance, d, d_t, (x, y))
                    held = d_t if last is None else last
                    cost = (3.0 * (horizon - free) + abs(d_t - base) + 0.6 * abs(d_t - held)
                            + (0.2 if blend == 1.2 else 0.0)
                            + sum(8.0 for o, gap, od in obs if o.speed <= MOVING and 0 < gap < COMMIT_GAP
                                  and (held - od) * (d_t - od) < 0))
                    if best is None or cost < best[0] - 1e-9:
                        best = (cost, d_t, pts, free, block, lateral)
            _, d_t, pts, free, block, lateral = best
            cap = wanted if clearance == sec["clearance"] else min(wanted, squeeze)
            if free < horizon - 1e-6:
                stop = math.sqrt(2 * 0.5 * self.robot["decel"] * max(0.0, free - 0.3))
                pace = self._pace(block, s, body)
                if pace > stop:  # 길을 막은 것이 앞서 달리는 로봇이면 멈추지 않고 뒤에 붙어 틈을 기다린다
                    stop, free = pace, horizon
                cap = min(cap, stop)
            if cap >= min(wanted, squeeze):
                break  # 원하는 여유로 갈 수 있다. 아니면 최소 여유로 한 번 더 찾는다.
        self._target = d_t - line[0]
        cap = min(cap, self._safe_speed(obs, s, ds, lateral, body))
        if cap < 0.05:
            self.mpc.reset()
            if not following and v < 0.1:
                step = self._sidestep(s, d, yaw, targets, obs)
                if step:
                    return step
            return Plan(0.0, 0.0, "follow" if following else "blocked", pts.tolist(), d_t, s, d)

        vx, wz, path = self._follow((x, y, yaw, v, self._w), pts, cap, free, horizon, obs, clearance, sec,
                                    (tr.width_right - body + SWAY + lateral, tr.width_left - body + SWAY - lateral))
        if overtaking:
            mode = "overtake"
        elif following:
            mode = "follow"
        else:
            mode = "avoid" if abs(d_t - base) > 0.1 else "track"
        return Plan(vx, wz, mode, path.tolist(), d_t, s, d, guide=pts.tolist())

    def _sidestep(self, s, d, yaw, targets, obs):
        """콘 바로 앞에 섰을 때 옆걸음으로 빠질 자리. 없으면 None."""
        tr = self.track
        clearance = MIN_CLEARANCE + 0.1  # 옮긴 뒤 측정 잡음으로 다시 막히지 않게 조금 더 비킨다
        ds = np.arange(0.0, 2.0 + STEP / 2, STEP)
        here = tr.to_xy(s, d)
        for d_t in sorted(targets, key=lambda q: abs(q - d)):
            if abs(d_t - d) < 0.05:
                continue
            slide = tr.to_xy(np.full(12, s), np.linspace(d, d_t, 12))
            clear = all(
                (np.hypot(slide[:, 0] - o.x, slide[:, 1] - o.y)
                 >= min(o.r + self.robot["body_radius"] + HARD_MARGIN,
                        math.hypot(o.x - here[0], o.y - here[1]) - 0.02)).all() for o, _, _ in obs)
            ahead = tr.to_xy(s + ds, np.full(len(ds), d_t))
            if clear and self._free_length(ahead, ds, 0.3, obs, clearance, d_t, d_t, slide[-1])[0] >= 1.5:
                heading = float(tr.heading(s))
                error = (heading - yaw + math.pi) % (2 * math.pi) - math.pi
                self._push = min(SIDESTEP_MAX, self._push + 0.005)
                side = math.copysign(self._push, d_t - d)
                limit = 0.5 * self._yaw_w[0]
                self._target, self._slide = d_t - float(tr._interp(s, self._line)), d_t
                self._steps += 1
                sway = WIGGLE[0] * (-1 if self._steps // WIGGLE[1] % 2 == 0 else 1)  # 뒤부터 디딘다
                return Plan(sway - side * math.sin(error), float(np.clip(error, -limit, limit)), "sidestep",
                            slide.tolist(), d_t, s, d, side * math.cos(error))
        return None

    def _speed_cap(self, s, s_path, ds, sec):
        """이 구간의 상한. 앞의 느린 구간과 굽은 길은 미리 감속한다."""
        tr = self.track
        kappa = np.abs(tr._interp(s_path, self._bend)) + 1e-6
        limit = np.minimum(self._bend_speed(kappa), [tr.speed_sector(q)["v_max"] for q in s_path])
        # 경계는 두 점 사이에 있을 수 있으므로 한 칸 앞당겨 줄인다.
        limit = np.sqrt(limit**2 + 2 * 0.5 * self.robot["decel"] * np.maximum(0, ds - STEP))
        return min(float(limit.min()), sec["v_max"], self.robot["verified_vmax"])

    def _bend_speed(self, kappa):
        return np.minimum(np.sqrt(LATERAL_ACCEL / kappa), self._turn_speed(kappa / 0.7))

    def _turn_speed(self, kappa):
        """이 곡률을 돌 수 있는 가장 빠른 속도. K1은 빠를수록 덜 돈다."""
        v = np.linspace(0.1, self._yaw_v[-1], 60)
        return np.interp(-np.asarray(kappa), -np.interp(v, self._yaw_v, self._yaw_w) / v, v)

    def _may_pass(self, s, cap, over, lead):
        o, gap, _, speed = lead
        if not over["allow"]:
            return False
        advantage = cap - speed
        # 시작한 추월은 조건이 조금 나빠져도 이어 간다.
        if advantage < over["min_advantage"] * (0.5 if self._passing else 1.0):
            return False
        if gap > 5.0:
            return False
        need = cap * (gap + PASS_MARGIN) / advantage
        reach = np.arange(0.0, min(need, self.track.length), 1.0)
        return self._passing or all(self.track.overtake_sector(s + q)["allow"] for q in reach)

    def _targets(self, base, over, lead, body):
        tr = self.track
        lo, hi = -(tr.width_right - body), tr.width_left - body
        if lo > hi:
            return [0.0]
        targets = np.unique(np.append(np.arange(lo, hi + 1e-9, 0.15), [base, hi]))
        if lead is not None and over["side"] != "auto":
            side = 1 if over["side"] == "left" else -1
            allowed = targets[side * (targets - lead[2]) > 0]
            if len(allowed):
                targets = allowed
        return targets

    def _free_length(self, pts, ds, v, obs, clearance, d, d_t, here):
        """장애물에 닿기 전까지 갈 수 있는 거리와 가장 먼저 막는 (장애물, 앞뒤 거리)."""
        free, block = ds[-1], None
        t = ds / v
        body = self.robot["body_radius"]
        for o, gap, od in obs:
            hard = o.r + body + HARD_MARGIN
            now = math.hypot(o.x - here[0], o.y - here[1])
            # 이미 여유 안쪽이면 더 가까워지지만 않으면 된다. 아니면 콘 옆에서 멈춰 버린다.
            need = min(max(hard, min(hard - HARD_MARGIN + clearance, now - 0.02)), now - 0.02)
            if gap < -0.3:
                # 뒤쪽 물체 때문에 멈추지는 않는다. 그 앞으로 끼어드는 것만 막는다.
                if o.speed > MOVING and gap > -PASS_MARGIN and abs(d - od) >= hard > abs(d_t - od):
                    return 0.0, None
                continue
            ox, oy = (o.x + o.vx * t, o.y + o.vy * t) if o.speed > MOVING else (o.x, o.y)
            hit = np.hypot(pts[:, 0] - ox, pts[:, 1] - oy) < need
            if hit.any() and ds[int(hit.argmax())] < free:
                free, block = ds[int(hit.argmax())], (o, gap)
        return free, block

    def _safe_speed(self, obs, s, ds, lateral, body):
        """앞에서 달리는 로봇이 갑자기 넘어져도 그 앞에서 설 수 있는 속도. 고른 길 위에 있는 로봇만 본다."""
        limit, a = math.inf, 0.75 * self.robot["decel"]
        for o, gap, od in obs:
            room = gap - o.r - body
            if o.speed <= MOVING or room <= 0 or abs(od - float(np.interp(gap, ds, lateral))) > o.r + body + 0.1:
                continue
            h = self.track.heading(s + gap)
            v = max(0.0, o.vx * math.cos(h) + o.vy * math.sin(h))
            limit = min(limit, math.sqrt((a * LAG) ** 2 + 2 * a * (room + v * v / (2 * RIVAL_BRAKE))) - a * LAG)
        return limit

    def _pace(self, block, s, body):
        """앞서 달리는 로봇에 맞춘 속도. 멈춘 것이나 옆에 있는 것이면 0."""
        if block is None or block[0].speed <= MOVING or block[1] <= block[0].r + body:
            return 0.0
        o, gap = block
        h = self.track.heading(s + gap)
        return max(0.0, o.vx * math.cos(h) + o.vy * math.sin(h) + 0.6 * (gap - o.r - body - TIGHT_GAP))

    @staticmethod
    def _keep(o, hard, clearance, now):
        """MPC가 지킬 중심 간격. 이미 가까우면 더 가까워지지만 않게 하되, 움직이는 로봇에게는 몸이 닿는 거리까지 줄이지 않는다."""
        want = hard + max(HARD_MARGIN, clearance)
        return min(want, max(now - 0.02, hard + HARD_MARGIN) if o.speed > MOVING else now - 0.02)

    def _follow(self, state, pts, cap, free, horizon, obs, clearance, sec, sides):
        x, y, yaw, v, _ = state
        way = math.atan2(*(pts[5] - pts[0])[::-1]) - yaw
        if abs((way + math.pi) % (2 * math.pi) - math.pi) < 1.0:
            near = []
            for o, gap, _ in obs:
                hard = o.r + self.robot["body_radius"]
                if gap > -0.3 or o.speed > MOVING:
                    near.append((o.x, o.y, *((o.vx, o.vy) if o.speed > MOVING else (0, 0)),
                                 self._keep(o, hard, clearance, math.hypot(o.x - x, o.y - y))))
            stop = free - 0.3 if free < horizon - 1e-6 else math.inf
            out = self.mpc.solve(state, pts, cap, stop, near, sides)
            if out:
                return out[0], out[1], out[2][:, :2]
        # 길을 등졌거나 MPC가 풀리지 않으면 앞의 한 점을 보고 천천히 돈다.
        self.mpc.reset()
        return (*self._steer(x, y, yaw, min(cap, SQUEEZE_SPEED), pts, sec["lookahead"]), pts)

    def _steer(self, x, y, yaw, v, pts, lookahead):
        dist = np.hypot(pts[:, 0] - x, pts[:, 1] - y)
        ahead = np.nonzero(dist >= lookahead)[0]
        i = int(ahead[0]) if len(ahead) else len(pts) - 1
        alpha = math.atan2(pts[i, 1] - y, pts[i, 0] - x) - yaw
        alpha = (alpha + math.pi) % (2 * math.pi) - math.pi
        if abs(alpha) > 1.0:  # 경로를 등졌으면 거의 제자리에서 돈다.
            return min(v, 0.1), math.copysign(0.8 * self._yaw_w[0], alpha)
        curvature = 2 * math.sin(alpha) / max(float(dist[i]), 0.3)
        v = min(v, float(self._turn_speed(abs(curvature) + 1e-6)))
        return v, curvature * v
