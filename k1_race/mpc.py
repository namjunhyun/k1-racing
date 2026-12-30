"""선형 시변 MPC. 계획기가 고른 길을 K1이 낼 수 있는 가속과 회전 안에서 따라간다.

상태 [x, y, yaw, v, w], 입력 [속도 목표, 회전 목표]. 직전 풀이 둘레에서 선형화해 OSQP로 푼다.
"""
import math

import numpy as np
import osqp
from scipy import sparse

N, DT = 20, 0.15          # 3초 앞까지
TAU_V, TAU_W = 0.35, 0.2  # 명령을 따라가는 지연 [s]. MuJoCo에서 잰 값. 실물에서 다시 잰다.
LATERAL = 1.0             # 원심 가속 한계 [m/s^2]
Q = np.array([6.0, 6.0, 1.5, 3.0, 0.1])  # 진행, 옆 벗어남, 방향, 속도, 회전
R = np.array([0.1, 0.1])
R_STEP = np.array([4.0, 1.0])  # 입력을 급히 바꾸는 값
SOFT = 400.0                   # 장애물 여유를 어기는 값
NX, NU = 5, 2


class MPC:
    def __init__(self, robot):
        self.robot = robot
        self.cap_v, self.cap_w = np.array(robot["yaw_capacity"], float).T
        self.reset()

    def reset(self):
        self.u = None

    def _step(self, z, u):
        x, y, yaw, v, w = z
        return np.array([x + DT * v * math.cos(yaw), y + DT * v * math.sin(yaw), yaw + DT * w,
                         v + (1 - math.exp(-DT / TAU_V)) * (u[0] - v), w + (1 - math.exp(-DT / TAU_W)) * (u[1] - w)])

    def _roll(self, z, u):
        out = [np.asarray(z, float)]
        for q in u:
            out.append(self._step(out[-1], q))
        return np.array(out)

    def solve(self, state, pts, cap, stop, obstacles, sides=None):
        """state [x,y,yaw,v,w], pts 따라갈 길, cap 속도 상한, stop 넘으면 안 되는 길 위 거리.

        sides: 길의 각 점에서 트랙 끝까지 남은 (오른쪽, 왼쪽) 폭. 장애물에 밀려도 이 밖으로는 나가지 않는다.
        obstacles: [(x, y, vx, vy, 필요한 중심 간격)]. 돌려주는 값: (vx, wz, 예측 궤적) 또는 None.
        """
        # 로봇을 원점으로 옮겨 푼다. 좌표가 크면 풀이 오차도 커진다.
        z0, home = np.asarray(state, float).copy(), np.array(state[:2], float)
        z0[:2] = 0
        pts = pts - home
        obstacles = [(ox - home[0], oy - home[1], *rest) for ox, oy, *rest in obstacles]
        seg = np.hypot(*np.diff(pts, axis=0).T)
        arc = np.concatenate([[0], np.cumsum(seg)])
        yaw = np.unwrap(np.arctan2(*np.gradient(pts, axis=0).T[::-1]))
        yaw += 2 * math.pi * round((z0[2] - yaw[0]) / (2 * math.pi))
        # 가속 한계로 나아가는 기준 진행. 길 끝에서 멈춘다.
        go, v, at = [], max(0.0, z0[3]), float(np.argmin(np.hypot(*(pts - z0[:2]).T)[:6]) * seg[0])
        for _ in range(N):
            room = max(0.0, min(stop, arc[-1]) - at)
            v = min(cap, v + self.robot["accel"] * DT, math.sqrt(2 * 0.5 * self.robot["decel"] * room))
            at += v * DT
            go.append((at, v))
        at, speed = np.array(go).T
        ref = np.column_stack([np.interp(at, arc, pts[:, 0]), np.interp(at, arc, pts[:, 1]),
                               np.interp(at, arc, yaw), speed, np.gradient(np.interp(at, arc, yaw), DT)])
        edge = None if sides is None else np.column_stack([np.interp(at, arc, q) for q in sides])
        first = self.u[0] if self.u is not None else np.array([z0[3], z0[4]])
        u = np.vstack([self.u[1:], self.u[-1:]]) if self.u is not None else ref[:, 3:]
        for _ in range(2):
            z = self._roll(z0, u)
            u = self._qp(z0, z, u, ref, first, cap, obstacles, edge)
            if u is None:
                self.u = None
                return None
        self.u = u
        z = self._roll(z0, u)
        z[:, :2] += home
        return min(max(float(u[0, 0]), 0.0), cap), float(u[0, 1]), z

    def _qp(self, z0, z, u, ref, first, cap, obstacles, edge):
        nz, nu = N * NX, N * NU
        size = nz + nu + N  # 마지막은 여유를 어긴 양
        cost, lin = np.zeros((size, size)), np.zeros(size)
        rows, lo, hi = [], [], []

        def add(row, low, high):
            rows.append(row)
            lo.append(low)
            hi.append(high)
        kv, kw = 1 - math.exp(-DT / TAU_V), 1 - math.exp(-DT / TAU_W)
        for k in range(N):
            i, j = k * NX, nz + k * NU
            c, s = math.cos(ref[k, 2]), math.sin(ref[k, 2])
            turn = np.eye(NX)
            turn[:2, :2] = [[c, s], [-s, c]]
            w = turn.T @ np.diag(Q) @ turn * (2.0 if k == N - 1 else 1.0)
            cost[i:i + NX, i:i + NX] = w
            lin[i:i + NX] = -w @ ref[k]
            cost[j:j + NU, j:j + NU] += np.diag(R + R_STEP)
            lin[j:j + NU] -= R * ref[k, 3:]
            if k:
                p = j - NU
                cost[p:p + NU, p:p + NU] += np.diag(R_STEP)
                cost[j:j + NU, p:p + NU] = cost[p:p + NU, j:j + NU] = -np.diag(R_STEP)
            else:
                lin[j:j + NU] -= R_STEP * first
            cost[nz + nu + k, nz + nu + k] = SOFT
            # 운동식
            yaw, v = z[k, 2], z[k, 3]
            a = np.eye(NX)
            a[0, 2], a[0, 3] = -DT * v * math.sin(yaw), DT * math.cos(yaw)
            a[1, 2], a[1, 3] = DT * v * math.cos(yaw), DT * math.sin(yaw)
            a[2, 4], a[3, 3], a[4, 4] = DT, 1 - kv, 1 - kw
            b = np.zeros((NX, NU))
            b[3, 0], b[4, 1] = kv, kw
            rest = self._step(z[k], u[k]) - a @ z[k] - b @ u[k]
            for q in range(NX):
                row = np.zeros(size)
                row[i + q] = 1
                row[j:j + NU] = -b[q]
                if k:
                    row[i - NX:i] = -a[q]
                    value = rest[q]
                else:
                    value = rest[q] + a[q] @ z0
                add(row, value, value)
            # 속도, 회전 한계. 빠를수록 덜 돈다.
            row = np.zeros(size)
            row[j] = 1
            add(row, 0.0, max(cap, 0.0))
            limit = min(float(np.interp(z[k + 1, 3], self.cap_v, self.cap_w)), LATERAL / max(z[k + 1, 3], 0.3))
            row = np.zeros(size)
            row[j + 1] = 1
            add(row, -limit, limit)
            # 가속 한계
            row = np.zeros(size)
            row[j] = 1
            if k:
                row[j - NU] = -1
                add(row, -np.inf, self.robot["accel"] * DT)
            else:
                add(row, -np.inf, max(first[0], z0[3]) + self.robot["accel"] * DT)
            row = np.zeros(size)
            row[nz + nu + k] = 1
            add(row, 0.0, np.inf)
            if edge is not None:  # 트랙 끝. 장애물 여유보다 두 배 강하게 지킨다.
                for sign, room in zip((-1, 1), edge[k]):
                    row = np.zeros(size)
                    row[i:i + 2] = sign * -s, sign * c
                    row[nz + nu + k] = -0.5
                    add(row, -np.inf, sign * float(c * ref[k, 1] - s * ref[k, 0]) + room)
            # 장애물: 지금 예측 위치에서 본 바깥쪽 반평면
            t = (k + 1) * DT
            for ox, oy, vx, vy, need in obstacles:
                center = np.array([ox + vx * t, oy + vy * t])
                # 길이 지나는 쪽으로 밀어낸다. 예측이 콘을 밟고 있어도 반대쪽으로 튀지 않는다.
                off = z[k + 1, :2] - center
                if math.hypot(*off) < 0.7 * need:
                    off = ref[k, :2] - center
                gap = math.hypot(*off)
                if gap > need + 1.5 or gap < 1e-3:
                    continue
                row = np.zeros(size)
                row[i:i + 2] = off / gap
                row[nz + nu + k] = 1
                add(row, float(off @ center) / gap + need, np.inf)
        solver = osqp.OSQP()
        solver.setup(sparse.csc_matrix(np.triu(cost)), lin, sparse.csc_matrix(np.array(rows)), np.array(lo),
                     np.array(hi), verbose=False, eps_abs=1e-3, eps_rel=1e-3, max_iter=2000, polishing=False)
        out = solver.solve(raise_error=False)
        if out.info.status not in ("solved", "solved inaccurate"):
            return None
        return out.x[nz:nz + nu].reshape(N, NU)
