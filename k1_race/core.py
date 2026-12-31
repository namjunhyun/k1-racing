"""트랙, 계획기, 감독기, 랩 계수, 기록을 묶는다. 시뮬레이터와 ROS 노드가 같은 것을 쓴다."""
import csv
import hashlib
import json
import math
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from . import cones
from .mpc import TAU_V
from .planner import Plan, Planner
from .supervisor import FALLEN, GETUP, RACE, SAFE_STOP, Inputs, Supervisor
from .track import LapCounter, Track, TrackError, build_centerline

MIN_SECTOR = 3.0  # 자동으로 나눌 때 이보다 짧은 구간은 옆에 붙인다 [m]
GAIN_TIME, GAIN_MAX = 0.7, 1.6  # 명령 대비 실제 속도의 비율을 재는 시간 [s]과 상한
LOG_PERIOD = 0.1  # 규정 제40조는 최소 5Hz
# 규정 제40조가 요구하는 구분: 보행, 정지, 전도, 복구, 안전정지
STATUS_NAME = {FALLEN: "fallen", GETUP: "recovering", SAFE_STOP: "safe_stop"}
COLUMNS = ["date", "time", "t_s", "x_m", "y_m", "speed_mps", "heading_rad", "yaw_rate_radps", "status",
           "control_mode", "external_intervention", "lap", "s_m", "d_m", "plan_mode", "cmd_vx_mps", "cmd_vy_mps",
           "cmd_wz_radps", "reason", "track_hash"]


@dataclass
class Sensors:
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    v: float = 0.0
    wz: float = 0.0
    obstacles: list = field(default_factory=list)
    obstacle_age: float = math.inf
    link: Inputs = field(default_factory=Inputs)


def load_robot(path):
    robot = json.loads(Path(path).read_text(encoding="utf-8"))
    for key in ("verified_vmax", "wz_command_max", "wz_ff", "body_radius", "accel", "decel"):
        value = robot[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value < 10:
            raise ValueError(f"{path}: {key} 값이 잘못됐습니다: {value}")
    table = robot["yaw_capacity"]
    if len(table) < 2 or any(not 0 <= q < 10 for row in table for q in row) or \
            any(a[0] >= b[0] or a[1] < b[1] or b[1] <= 0 for a, b in zip(table, table[1:])):
        raise ValueError(f"{path}: yaw_capacity는 속도가 커지고 회전이 줄어드는 [속도, 회전] 목록이어야 합니다")
    if not 0 <= robot["wz_ki"] < 10:
        raise ValueError(f"{path}: wz_ki 값이 잘못됐습니다")
    if not isinstance(robot["require_operator_link"], bool) or not isinstance(robot["race_laps"], int):
        raise ValueError(f"{path}: require_operator_link 또는 race_laps 값이 잘못됐습니다")
    return robot


class RaceCore:
    def __init__(self, track_path, robot, log_dir):
        self.path, self.robot, self.log_dir = Path(track_path), robot, Path(log_dir)
        self.lock = threading.RLock()
        self.supervisor = Supervisor(robot)
        self.race_mode = False
        self.track = None
        self.sensors, self.plan, self.out = Sensors(), None, None
        self._yaw_fix, self._tick_at = 0.0, None
        self._speed_at, self._sent, self._sent_avg, self._went_avg = None, 0.0, 0.0, 0.0
        self._recording = None
        self._log = self._log_file = None
        self._log_at = -math.inf
        if self.path.exists():
            self._use(Track.load(self.path, robot["verified_vmax"]))

    def _use(self, track):
        self.track = track
        self.planner = Planner(track, self.robot)
        self.fix = cones.PoseFix(track.cones)
        self.laps = LapCounter(track.length)
        self.hash = hashlib.sha256(json.dumps(track.to_dict(), sort_keys=True).encode()).hexdigest()[:12]

    # --- 주기 실행 ---
    def tick(self, now, sensors):
        with self.lock:
            pose_ok = sensors.link.odom_age < 0.5 and all(
                math.isfinite(q) for q in (sensors.x, sensors.y, sensors.yaw, sensors.v))
            link = sensors.link
            if self._recording is not None and pose_ok:
                last = self._recording[-1] if self._recording else None
                if last is None or math.dist(last, (sensors.x, sensors.y)) > 0.1:
                    self._recording.append((sensors.x, sensors.y))
                self._cone_map.add(sensors.obstacles)
            elif self.track is not None and pose_ok:
                sensors = self._corrected(sensors)
            self.sensors = sensors
            if self.track is None or not pose_ok:
                # 트랙이 없거나 위치를 모르면 달릴 수 없다.
                self.plan = None
                link = replace(link, vx=0.0, vy=0.0, wz=0.0, odom_age=math.inf)
            else:
                self.plan = self._plan(sensors)
                if self.supervisor.state in (RACE, FALLEN, GETUP):
                    self.laps.update(self.plan.s, now)
                link = replace(link, vx=self._speed_command(now, sensors.v), vy=self.plan.vy, wz=self._yaw_command(now, sensors.wz),
                               finished=self.laps.laps >= self.robot["race_laps"])
            self.out = self.supervisor.step(now, link)
            self._write_log(now)
            return self.out

    def _corrected(self, q):
        """콘 지도에 맞춰 위치와 장애물을 같이 옮긴다. 지도가 없으면 그대로다."""
        if not self.track.cones or not all(math.isfinite(v) for o in q.obstacles for v in (o.x, o.y, o.vx, o.vy)):
            return q
        if q.obstacle_age < 0.05:
            self.fix.update(q.obstacles)
        x, y, yaw = self.fix.pose(q.x, q.y, q.yaw)
        moved = [replace(o, **dict(zip(("x", "y", "vx", "vy"), (*self.fix.pose(o.x, o.y, 0)[:2],
                                                                *self.fix.turn(o.vx, o.vy))))) for o in q.obstacles]
        return replace(q, x=x, y=y, yaw=yaw, obstacles=moved)

    def _speed_command(self, now, measured):
        """푹신한 땅에서 보행 정책은 시킨 것보다 최대 1.4배 빠르게 나가다 넘어진다. 그 비율을 재서 명령을 줄인다."""
        dt = min(0.2, max(0.0, now - (self._speed_at if self._speed_at is not None else now)))
        self._speed_at = now
        self._sent += (1 - math.exp(-dt / TAU_V)) * ((self.out.vx if self.out else 0.0) - self._sent)  # 로봇이 명령을 따라가는 지연
        slow = 1 - math.exp(-dt / GAIN_TIME)
        self._sent_avg += slow * (self._sent - self._sent_avg)
        self._went_avg += slow * (measured - self._went_avg)
        gain = self._went_avg / self._sent_avg if self._sent_avg > 0.5 else 1.0
        return self.plan.vx / min(GAIN_MAX, max(1.0, gain))  # 느리게 나간다고 더 세게 밀지는 않는다

    def _yaw_command(self, now, measured):
        """K1은 회전 명령을 절반쯤만 따라온다. 실제 회전을 보며 명령을 키운다."""
        dt = 0.0 if self._tick_at is None else min(0.2, max(0.0, now - self._tick_at))
        self._tick_at = now
        want = self.plan.wz
        if self.supervisor.state != RACE or not math.isfinite(measured):
            self._yaw_fix = 0.0
        else:
            self._yaw_fix = min(1.0, max(-1.0, self._yaw_fix + self.robot["wz_ki"] * (want - measured) * dt))
        return self.robot["wz_ff"] * want + self._yaw_fix

    def _plan(self, q):
        bad = any(not all(map(math.isfinite, (o.x, o.y, o.vx, o.vy, o.r))) or o.r < 0 for o in q.obstacles)
        if q.obstacle_age > 0.5 or bad:  # 앞을 못 보거나 값이 깨졌으면 달리지 않는다.
            s, d = self.track.project((q.x, q.y), self.planner._s)
            return Plan(0.0, 0.0, "blind", [], 0.0, s, d)
        return self.planner.plan(q.x, q.y, q.yaw, q.v, q.obstacles, q.wz if math.isfinite(q.wz) else 0.0)

    # --- 명령 ---
    def start(self):
        with self.lock:
            if self._recording is not None:
                raise TrackError("트랙을 기록하는 중에는 시작할 수 없습니다")
            if self.track is None:
                raise TrackError("트랙이 없습니다. 먼저 트랙을 따세요")
            self.supervisor.start()

    def stop(self, why="패널 정지"):
        with self.lock:
            self.supervisor.stop(why)

    def bend_sectors(self):
        """트랙을 직선과 곡선으로 나눈 속도 구간. 저장하지는 않는다. 곡선의 최고 속도는 굽은 정도의 가운데 값에 맞춘다."""
        with self.lock:
            if self.track is None:
                raise TrackError("트랙이 없습니다. 먼저 트랙을 따세요")
            tr, top = self.track, self.robot["verified_vmax"]
            at = np.arange(0, tr.length, 0.5)
            able = np.minimum(self.planner._bend_speed(np.abs(tr.curvature(at)) + 1e-6), top)
            slow = tight = able < 0.85 * top
            n = max(1, round(MIN_SECTOR / 2 / 0.5))
            for value in (True, False):  # 짧은 직선은 곡선에, 그다음 짧은 곡선은 직선에 붙인다
                grown = np.any([np.roll(slow == value, k) for k in range(-n, n + 1)], 0)
                keep = np.all([np.roll(grown, k) for k in range(-n, n + 1)], 0)
                slow = keep if value else ~keep
            starts = [k for k in range(len(at)) if slow[k] != slow[k - 1]] or [0]
            base = {k: v for k, v in tr.speed_sectors[0].items() if k != "start_s"}
            out = []
            for i, k in enumerate(starts):
                end = starts[(i + 1) % len(starts)]
                span = np.arange(k, end if end > k else end + len(at)) % len(at)
                out.append({**base, "start_xy": [round(float(q), 3) for q in tr.to_xy(at[k])],
                            "v_max": min(top, round(float(np.median(able[span][tight[span]])), 1)) if slow[k] and tight[span].any() else top,
                            "curve": bool(slow[k])})
            return out

    def set_race_mode(self, on):
        with self.lock:
            self._need_still("경기 모드는")
            self.race_mode = bool(on)

    def reset_run(self):
        """랩을 0으로 되돌리고 새 기록 파일을 연다."""
        with self.lock:
            self._need_still("랩 초기화는")
            if self.track:
                self._use(self.track)
            self.close()

    def set_track(self, data):
        with self.lock:
            self._editable()
            track = Track.from_dict(data, self.robot["verified_vmax"])
            moved = self.track is None or track.points.shape != self.track.points.shape or \
                abs(track.points - self.track.points).max() > 1e-3
            if moved:
                self._need_still("경로 변경은")
            track.save(self.path)
            laps = None if moved else self.laps
            self._use(track)
            if laps:
                self.laps = laps

    def record_start(self):
        with self.lock:
            self._editable()
            self._need_still("트랙 기록은")
            self._recording, self._cone_map = [], cones.ConeMap()

    def record_cancel(self):
        with self.lock:
            self._recording = None

    def record_finish(self):
        with self.lock:
            self._editable()
            if self._recording is None:
                raise TrackError("기록 중이 아닙니다")
            found = self._cone_map.cones().tolist()
            try:
                line, left, right = cones.center(self._recording, found)
                if min(left, right) < 0.3:
                    raise TrackError("콘 사이가 너무 좁습니다")
                self.line_from = f"콘 {len(found)}개"
            except TrackError as why:  # 콘이 모자라면 걸은 길을 그대로 쓴다
                line, left, right, found = build_centerline(self._recording), None, None, []
                self.line_from = f"걸은 길 ({why})"
            track, dropped = self.track.with_centerline(line) if self.track else (Track.new(line), [])
            track.cones = found
            if left:
                track.width_left, track.width_right = left, right
                for sec in track.speed_sectors:  # 트랙이 좁아졌으면 치우침도 그 안으로 들인다
                    sec["d_offset"] = min(left, max(-right, sec["d_offset"]))
            track.save(self.path)
            self._use(track)
            self._recording = None
            return dropped

    def backups(self):
        return sorted((p.name for p in (self.path.parent / "backups").glob(f"{self.path.stem}-*.json")), reverse=True)

    def restore(self, name):
        with self.lock:
            if name not in self.backups():  # 목록에 있는 이름만 받는다. 경로 조작을 막는다.
                raise TrackError("없는 백업입니다")
            old = Track.load(self.path.parent / "backups" / name, self.robot["verified_vmax"])
            self.set_track(old.to_dict())

    def _editable(self):
        if self.race_mode:
            raise PermissionError("경기 모드에서는 바꿀 수 없습니다")

    def _need_still(self, what):
        if self.supervisor.state in (RACE, FALLEN, GETUP):
            raise TrackError(f"{what} 정지한 뒤에 할 수 있습니다")

    # --- 상태와 기록 ---
    def status(self):
        with self.lock:
            q, p, link = self.sensors, self.plan, self.sensors.link

            def num(v, n=3):
                return round(v, n) if v is not None and math.isfinite(v) else None
            return {
                "state": self.supervisor.state, "reason": self.supervisor.reason, "race_mode": self.race_mode,
                "x": num(q.x), "y": num(q.y), "yaw": num(q.yaw), "v": num(q.v, 2),
                "s": num(p.s, 2) if p else None, "d": num(p.d, 2) if p else None,
                "plan": p.mode if p else None, "path": [[num(a, 2), num(b, 2)] for a, b in p.path[::3]] if p else [],
                "obstacles": [[num(o.x, 2), num(o.y, 2), num(o.r, 2), num(o.speed, 2)] for o in q.obstacles],
                "laps": self.laps.laps if self.track else 0, "race_laps": self.robot["race_laps"],
                "lap_times": [round(t, 1) for t in self.laps.times] if self.track else [],
                "mode": link.mode, "authority": link.authority,
                "checks": {
                    "RC 조종기": link.rc_ok, "API 권한": link.authority == "API",
                    "보행 모드": link.mode == "Velocity",
                    "정지 장치": not self.robot["require_operator_link"] or link.operator_age <= 0.5,
                    "IMU": link.imu_age <= 0.2, "위치추정": link.odom_age <= 0.5, "장애물 인식": q.obstacle_age <= 0.5,
                },
                "recording": len(self._recording) if self._recording is not None else None,
                "track_hash": self.hash if self.track else None, "verified_vmax": self.robot["verified_vmax"],
            }

    def _write_log(self, now):
        if self.supervisor.state not in (RACE, SAFE_STOP, FALLEN, GETUP) or now - self._log_at < LOG_PERIOD - 1e-6:
            return
        self._log_at = now
        if self._log is None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            name = f"run-{time.strftime('%Y%m%d-%H%M%S')}-{time.time_ns() % 10**6:06d}"
            self._log_file = open(self.log_dir / f"{name}.csv", "w", newline="", encoding="utf-8")
            self._log = csv.writer(self._log_file)
            self._log.writerow(COLUMNS)
            if self.track:
                (self.log_dir / f"{name}.track.json").write_text(json.dumps(self.track.to_dict()), encoding="utf-8")
        q, p, o = self.sensors, self.plan, self.out
        wall = time.time()
        status = STATUS_NAME.get(o.state) or ("walking" if q.v > 0.05 else "stopped")
        # 권한이 API가 아니면 사람이 조작 중이다.
        control = "autonomous" if q.link.authority == "API" else "manual"
        self._log.writerow([
            time.strftime("%Y-%m-%d", time.localtime(wall)),
            time.strftime("%H:%M:%S", time.localtime(wall)) + f".{int(wall * 1000) % 1000:03d}",
            f"{now:.3f}", f"{q.x:.3f}", f"{q.y:.3f}", f"{q.v:.3f}", f"{q.yaw:.4f}", f"{q.wz:.4f}", status, control,
            int(control == "manual" or q.link.operator_stop), self.laps.laps if self.track else 0,
            f"{p.s:.2f}" if p else "", f"{p.d:.3f}" if p else "", p.mode if p else "", f"{o.vx:.3f}", f"{o.vy:.3f}", f"{o.wz:.3f}",
            o.reason, self.hash if self.track else ""])
        self._log_file.flush()

    def close(self):
        with self.lock:
            if self._log_file:
                self._log_file.close()
            self._log = self._log_file = None
