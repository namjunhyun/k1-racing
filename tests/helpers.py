import math

from k1_race.planner import Obstacle, Planner

DT = 0.05


def drive(track, robot, cones=(), bots=(), seconds=30.0, s0=0.0, d0=0.0, planner=None):
    """이상적인 운동학으로 계획기를 돌린다. bots: [s, d, 속도]를 기준 경로를 따라 움직인다."""
    planner = planner or Planner(track, robot)
    x, y = track.to_xy(s0, d0)
    yaw, v, w = float(track.heading(s0)), 0.0, 0.0
    bots = [list(b) for b in bots]
    log = []
    for k in range(int(seconds / DT)):
        obstacles = [Obstacle(*track.to_xy(s, d), 0, 0, r) for s, d, r in cones]
        for b in bots:
            b[0] += b[2] * DT
            h = track.heading(b[0])
            obstacles.append(Obstacle(*track.to_xy(b[0], b[1]), b[2] * math.cos(h), b[2] * math.sin(h), 0.35))
        plan = planner.plan(x, y, yaw, v, obstacles)
        v += max(-robot["decel"] * DT, min(robot["accel"] * DT, plan.vx - v))
        w += (plan.wz - w) * 0.3
        yaw += w * DT
        x += (v * math.cos(yaw) - plan.vy * math.sin(yaw)) * DT
        y += (v * math.sin(yaw) + plan.vy * math.cos(yaw)) * DT
        room = min((math.hypot(o.x - x, o.y - y) - o.r - robot["body_radius"] for o in obstacles), default=9.0)
        s, d = track.project((x, y))
        log.append({"t": k * DT, "s": s, "d": d, "v": v, "mode": plan.mode, "room": room,
                    "bots": [b[0] for b in bots]})
    return log


def progress(track, log):
    total = 0.0
    for a, b in zip(log, log[1:]):
        total += float(track.delta(b["s"], a["s"]))
    return total
