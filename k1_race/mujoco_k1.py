"""MuJoCo에서 공식 K1 모델을 공식 보행 정책으로 걷게 한다.

정책 입력 구성과 보행 박자는 ai_sapiens_sim2real(observations.cpp, gait_clock.cpp)을 그대로 따른다.
준비: scripts/fetch_k1.sh, pip install mujoco onnxruntime
"""
import colorsys
import functools
import math
from collections import deque
from pathlib import Path

import mujoco
import numpy as np
import onnxruntime
import yaml

ASSETS = Path(__file__).resolve().parent.parent / "external" / "ai_sapiens"
MODEL = "ai_sapiens_description/mujoco/k1_rev3/scene.xml"
POLICIES = "ai_sapiens_sim2real/assets/k1/locomotion/velocity"
GETUP = "ai_sapiens_sim2real/assets/k1/mimic/lie_and_get_up"
GETUP_TILT = math.radians(35)  # 시작 자세와 이만큼 넘게 다르면 K1이 기립을 거부한다
# VLP-32C 925g + 어댑터, 안테나, 배선 추정치. 실물을 재면 바꾼다.
PAYLOAD_KG = 1.5
PAYLOAD_POS = (0.0, 0.0, 0.62)  # torso_link 기준, 머리 위
# VLP-32C: 32줄의 위아래 각도, 10Hz일 때 0.2도 간격으로 한 바퀴
BEAMS = np.radians([-25, -15.639, -11.31, -8.843, -7.254, -6.148, -5.333, -4.667, -4, -3.667, -3.333, -3, -2.667,
                    -2.333, -2, -1.667, -1.333, -1, -.667, -.333, 0, .333, .667, 1, 1.333, 1.667, 2.333, 3.333, 4.667,
                    7, 10.333, 15])
_e, _a = np.meshgrid(BEAMS, np.radians(np.arange(0, 360, 0.2)))
RAYS = np.stack([np.cos(_e) * np.cos(_a), np.cos(_e) * np.sin(_a), np.sin(_e)], -1).reshape(-1, 3)


def bumps(spec, height, seed=0, size=(60.0, 40.0), cell=0.1):
    """평평한 바닥을 낮은 곳과 높은 곳의 차이가 약 height[m]인 울퉁불퉁한 땅으로 바꾼다.

    ponytail: 단단한 땅이다. 눈처럼 발이 빠지고 다져지는 바닥은 흉내 내지 못한다.
    """
    ny, nx = int(size[1] / cell), int(size[0] / cell)
    z = np.random.default_rng(seed).standard_normal((ny, nx))
    kernel = np.exp(-0.5 * (np.arange(-6, 7) / 2.0) ** 2)  # 약 0.5~1m 간격의 굴곡
    for axis in (0, 1):
        z = np.apply_along_axis(np.convolve, axis, z, kernel, "same")
    low, high = np.percentile(z, [1, 99])
    z = np.clip((z - low) / (high - low), 0, 1)
    spec.add_hfield(name="bumps", nrow=ny, ncol=nx, size=[size[0] / 2, size[1] / 2, height, 0.1],
                    userdata=z.ravel().tolist())
    floor = spec.geom("floor")
    floor.type, floor.hfieldname, floor.pos = mujoco.mjtGeom.mjGEOM_HFIELD, "bumps", [0, 0, -height / 2]


def _smoothstep(v):
    v = min(max(v, 0.0), 1.0)
    return v * v * (3 - 2 * v)


class GaitClock:
    def __init__(self, params, dt):
        # 이 저장소의 walk_natural 형식(속도 구간 하나, activation_region 있음)만 옮겼다.
        if len(params["periods"]) != 1 or "activation_region" not in params or params.get("low_speed_priority"):
            raise ValueError("지원하지 않는 gait_phase 형식입니다")
        self.p, self.a, self.dt = params, params["activation_region"], dt
        self.phase, self.activation, self.first = params["reset_phase"], 0.0, True

    def observe(self, cmd):
        p, a = self.p, self.a
        planar, yaw = math.hypot(cmd[0], cmd[1]), abs(cmd[2])
        stand = p["stand_command_norm_plus_yaw_threshold"]
        if self.first:
            self.first = False
        else:
            target = (_smoothstep((planar + yaw - stand) / a["moving_fade_width"])
                      * _smoothstep((a["planar_max"] - planar) / a["planar_fade_width"])
                      * _smoothstep((a["yaw_max"] - yaw) / a["yaw_fade_width"])
                      * _smoothstep((a["lateral_max"] - abs(cmd[1])) / a["lateral_fade_width"]))
            rise = 1 - math.exp(-self.dt / a["activation_rise_tau"])
            self.activation = min(self.activation + rise * (target - self.activation), target)
            self.phase = (self.phase + self.dt / p["periods"][0]) % 1.0
        if not planar + yaw > stand:
            return [0.0] * 6
        out = []
        for offset in p["offsets"]:
            angle = 2 * math.pi * ((self.phase + offset) % 1.0)
            out += [math.sin(angle), math.cos(angle)]
        return [self.activation * v for v in out + p["swing_ratios"] * 2]


class WalkPolicy:
    def __init__(self, name="walk_natural"):
        root = ASSETS / POLICIES / name
        self.cfg = yaml.safe_load((root / "params/sim2real.yaml").read_text())
        opts = onnxruntime.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.net = onnxruntime.InferenceSession(str(root / "exported/policy.onnx"), opts, ["CPUExecutionProvider"])
        self.input = self.net.get_inputs()[0]
        self.joints, self.dt = self.cfg["policy_joints"], self.cfg["step_dt"]
        prop = [self.cfg["joint_properties"][j] for j in self.joints]
        self.default = np.array([p["default_position"] for p in prop])
        self.kp = np.array([p["stiffness"] for p in prop])
        self.kd = np.array([p["damping"] for p in prop])
        act = self.cfg["actions"]["joint_pos"]
        self.scale, self.offset = np.array(act["scale"]), np.array(act["offset"])
        ranges = self.cfg["commands"]["base_velocity"]["ranges"]
        self.low, self.high = np.array([ranges[k] for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")]).T
        self.reset()

    def reset(self):
        self.last = np.zeros(len(self.joints))
        self.history = {}
        gait = self.cfg["observations"].get("gait_phase")
        self.clock = GaitClock(gait["params"], self.dt) if gait else None

    def __call__(self, gyro, gravity, cmd, q, dq):
        """정책 관절 순서의 목표 각도를 돌려준다."""
        cmd = np.clip(cmd, self.low, self.high)
        raw = {"base_ang_vel": gyro, "projected_gravity": gravity, "velocity_commands": cmd,
               "joint_pos": q - self.default, "joint_vel": dq, "actions": self.last}
        raw["joint_pos_rel"], raw["joint_vel_rel"], raw["last_action"] = q - self.default, dq, self.last
        if self.clock:
            raw["gait_phase"] = self.clock.observe(cmd)
        parts = []
        for name, term in self.cfg["observations"].items():
            value = np.asarray(raw[name], float)
            if term["clip"]:
                value = np.clip(value, *term["clip"])
            value = value * np.array(term["scale"])
            n = term["history_length"]
            past = self.history.setdefault(name, deque([value] * n, maxlen=n))
            past.append(value)
            parts += past
        obs = np.concatenate(parts).astype(np.float32)[None]
        self.last = self.net.run(None, {self.input.name: obs})[0][0].astype(float)
        return self.last * self.scale + self.offset


def _quat_mat(xyzw):
    x, y, z, w = np.asarray(xyzw).T / np.linalg.norm(xyzw, axis=1)
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


def _six(rot):
    return rot[..., :, :2].reshape(*rot.shape[:-2], 6)


def _rotvec(rot):
    w = np.array([rot[2, 1] - rot[1, 2], rot[0, 2] - rot[2, 0], rot[1, 0] - rot[0, 1]])
    s = np.linalg.norm(w)
    return w * (math.atan2(s, np.trace(rot) - 1) / s if s > 1e-9 else 0.5)


class GetUpMotion:
    """기립 동작 기준. 속도는 앞뒤 프레임의 차이로 구한다."""

    def __init__(self, path, dt):
        raw = np.loadtxt(path, delimiter=",")
        n = len(raw)
        a, b = np.maximum(np.arange(n) - 1, 0), np.minimum(np.arange(n) + 1, n - 1)
        span = (b - a)[:, None] * dt
        self.pos, self.rot, self.q = raw[:, :3], _quat_mat(raw[:, 3:7]), raw[:, 7:]
        self.dq = (self.q[b] - self.q[a]) / span
        self.vel = (self.pos[b] - self.pos[a]) / span
        self.omega = np.array([_rotvec(self.rot[j] @ self.rot[i].T) for i, j in zip(a, b)]) / span


class GetUpPolicy:
    """공식 기립 정책. 입력 구성은 blinkmimic_observation.cpp를 그대로 따른다."""

    def __init__(self):
        root = ASSETS / GETUP
        self.cfg = yaml.safe_load((root / "params/sim2real.yaml").read_text())
        opts = onnxruntime.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.net = onnxruntime.InferenceSession(str(root / "exported/policy.onnx"), opts, ["CPUExecutionProvider"])
        self.input = self.net.get_inputs()[0].name
        self.joints, self.dt = self.cfg["policy_joints"], self.cfg["step_dt"]
        prop = [self.cfg["joint_properties"][j] for j in self.joints]
        self.default = np.array([p["default_position"] for p in prop])
        self.kp = np.array([p["stiffness"] for p in prop])
        self.kd = np.array([p["damping"] for p in prop])
        self.scale = np.array(self.cfg["actions"]["joint_pos"]["scale"])
        self.motions = [GetUpMotion(root / "params" / f"get_up_{side}.csv", self.dt)
                        for side in ("face_up", "face_down")]

    def begin(self, rot):
        """누운 방향에 맞는 동작을 고른다. 옆으로 누워 있으면 False."""
        error = [math.acos(min(1.0, max(-1.0, float(m.rot[0][2] @ rot[2])))) for m in self.motions]
        k = int(np.argmin(error))
        if error[k] > GETUP_TILT:
            return False
        self.m, self.i, self.history, self.last = self.motions[k], 0, None, np.zeros(len(self.joints))
        # 동작 기준의 방향을 로봇이 누운 방향에 맞춘다(세계 z축 둘레 회전만).
        delta = rot @ self.m.rot[0].T
        yaw = math.atan2(delta[1, 0] - delta[0, 1], delta[0, 0] + delta[1, 1])
        c, s = math.cos(yaw), math.sin(yaw)
        self.align = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        return True

    @property
    def done(self):
        return self.i >= len(self.m.pos)

    def __call__(self, gyro, rot, q, dq):
        m, i = self.m, self.i
        frame = np.concatenate([q - self.default, dq, gyro, -rot[2], self.last,
                                _six((self.align @ rot).T @ m.rot[i])])
        self.history = np.tile(frame, (10, 1)) if self.history is None else np.vstack([self.history[1:], frame])
        c, s = m.rot[i][:2, 0] / math.hypot(*m.rot[i][:2, 0])
        heading = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        goal = []
        for k in np.minimum(i + 1 + np.arange(10), len(m.pos) - 1):
            goal += [heading @ (m.pos[k] - m.pos[i]), _six(heading @ m.rot[k]), m.rot[k].T @ m.vel[k],
                     m.rot[k].T @ m.omega[k], m.q[k], 0.1 * m.dq[k]]
        obs = np.concatenate([self.history.ravel(), *goal]).astype(np.float32)[None]
        self.last = self.net.run(None, {self.input: obs})[0][0].astype(float)
        self.i += 1
        return self.last * self.scale + self.default


# k1_config.yaml의 ready_pose: 3초에 걸쳐 이 자세로 간다. 왼다리, 오른다리, 허리, 왼팔, 오른팔 순서
READY_Q = np.array([-.18, 0, 0, .36, -.18, 0] * 2 + [0, .2, .25, 0, .95, .15, .2, -.25, 0, .95, -.15])
READY_KP = np.array([100, 100, 100, 150, 40, 40] * 2 + [200] + [40] * 10, float)
READY_KD = np.array([2, 2, 2, 4, 2, 2] * 2 + [5] + [10] * 10, float)


RIVAL = 4  # 상대 몸통(충돌 형상)의 모둠. 라이다에는 보이고 영상에는 겉모양만 나온다


@functools.lru_cache(1)
def gait():
    """우리 보행 정책으로 2m/s 걷는 K1의 부품 자세. 첫 줄은 선 자세, 나머지는 한 걸음 주기. (위치, 방향, 한 주기의 거리)"""
    k1 = K1((), payload=0, policy=str(ASSETS.parent.parent / "policies" / "k1_race_v1"))
    m, d = k1.model, k1.data
    ids = [b for b in range(1, m.nbody) if m.body_geomnum[b] and m.body(b).name != "world"]
    rows, joints, x = [], [], []

    def shot():
        half = -k1.yaw / 2
        back = np.array([math.cos(half), 0, 0, math.sin(half)])
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, back)
        q = np.zeros((len(ids), 4))
        for row, b in zip(q, ids):
            mujoco.mju_mulQuat(row, back, d.xquat[b])
        rows.append(((d.xpos[ids] - [*d.qpos[:2], 0]) @ rot.reshape(3, 3).T, q))
        joints.append(d.qpos[k1.qadr].copy())
        x.append(float(d.qpos[0]))
    shot()
    for i in range(400):
        k1.step((min(2.0, 0.02 * i), 0, 0))
        if i >= 250:
            shot()
    joints = np.array(joints[1:])
    n = 25 + int(np.argmin([np.abs(joints[:60] - joints[j:60 + j]).mean() for j in range(25, 80)]))
    return (np.array([r[0] for r in rows[:n + 1]]), np.array([r[1] for r in rows[:n + 1]]), x[1 + n] - x[1])


class K1:
    """K1 한 대와 콘, 움직이는 상대가 있는 세계."""

    def __init__(self, cones=(), rivals=0, policy="walk_natural", payload=PAYLOAD_KG, friction=None, pose=(0, 0, 0),
                 rough=0.0, seed=0, payload_pos=PAYLOAD_POS, venue=None, film=False,
                 area=(60.0, 40.0)):
        """film: 영상을 찍을 때만 켠다. 상대의 겉모양까지 넣어 느려진다."""
        spec = mujoco.MjSpec.from_file(str(ASSETS / MODEL))
        if rough:
            bumps(spec, rough, seed, area)
        ground = venue(spec) if venue else None
        if payload:
            r = 0.05
            i = 0.4 * payload * r * r
            box = spec.body("torso_link").add_body(name="payload", pos=payload_pos)
            box.mass, box.inertia, box.explicitinertial = payload, [i, i, i], True
            box.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.05, 0.043, 0], contype=0, conaffinity=0,
                         density=0, rgba=[.1, .1, .1, 1], group=2)
        for k, (x, y, r) in enumerate(cones):
            body = spec.worldbody.add_body(name=f"cone{k}", pos=[x, y, ground.height(x, y) if ground else 0])
            if not k:  # 밑이 넓고 위가 뾰족한 0.7m 러버콘
                a = np.arange(16) * math.pi / 8
                ring = r * np.column_stack([np.cos(a), np.sin(a), 0 * a])
                spec.add_mesh(name="cone", uservert=np.vstack(
                    [ring, ring + [0, 0, .04], ring * .15 + [0, 0, .7]]).ravel())
                for name, z in (("low", .30), ("high", .42)):
                    spec.add_mesh(name=f"band_{name}", uservert=np.vstack(
                        [ring * (1.03 - .85 * (h - .04) / .66) + [0, 0, h] for h in (z, z + .08)]).ravel())
            body.add_geom(name=f"cone{k}", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="cone", rgba=[1, .32, .05, 1])
            for name in ("low", "high") if film else ():
                body.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"band_{name}", group=2, contype=0, conaffinity=0,
                              rgba=[1, 1, 1, 1])
        links = [b for b in spec.body("pelvis").find_all("body") if b.geoms and b.name != "payload"] if rivals else []
        links = [spec.body("pelvis"), *links] if rivals else []
        self.links = len(links)
        shapes = [[(g.meshname, g.pos.copy(), g.quat.copy(), g.type, g.size.copy(), g.contype > 0, g.material)
                   for g in b.geoms if g.contype or film] for b in links]
        for k in range(rivals):  # 상대도 K1이다. 걸음은 기록한 것을 돌린다.
            for link, parts in zip(links, shapes):
                body = spec.worldbody.add_body(name=f"rival{k}_{link.name}", mocap=True)
                for mesh, pos, quat, kind, size, solid, material in parts:
                    g = body.add_geom(type=kind, pos=pos, quat=quat, size=size, contype=int(solid), conaffinity=int(solid),
                                      group=RIVAL if solid else 2)
                    if mesh:
                        g.meshname = mesh
                    if not solid:
                        g.material = material
                        if link.name == "torso_link" and material == "mat_01":  # 우리와 구분하는 가슴판 색
                            g.rgba = [*colorsys.hsv_to_rgb(k * 0.618 % 1, 0.75, 0.85), 1]
        self.model = spec.compile()
        self.model.opt.timestep = 0.002
        if friction is not None:
            self.model.geom("floor").friction[0] = friction
            self.model.geom("floor").priority[0] = 1  # 발 재질과 섞지 않고 이 값을 쓴다
        self.data = mujoco.MjData(self.model)
        self.policy = WalkPolicy(policy)
        m = self.model
        self.qadr = np.array([m.joint(j).qposadr[0] for j in self.policy.joints])
        self.vadr = np.array([m.joint(j).dofadr[0] for j in self.policy.joints])
        self.act = np.array([m.actuator(f"{j}_motor").id for j in self.policy.joints])
        self.limit = m.actuator_ctrlrange[self.act, 1]
        self.pelvis = m.body("pelvis").id
        self.things = {g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(("cone", "rival"))}
        self.substeps = round(self.policy.dt / m.opt.timestep)
        x, y, yaw = pose
        self.data.qpos[:7] = [x, y, 0.80, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        self.data.qpos[self.qadr] = self.policy.default
        mujoco.mj_forward(m, self.data)
        # 발바닥이 바닥에 닿는 높이에서 시작한다.
        foot = min(self._lowest(g) for g in range(m.ngeom)
                   if m.geom_contype[g] and "ankle_roll" in m.body(m.geom_bodyid[g]).name)
        self.data.qpos[2] -= foot - 0.002 - rough / 2  # 튀어나온 곳에 발이 박히지 않게
        if ground:  # 발밑에서 가장 높은 곳
            near = np.linspace(-0.3, 0.3, 7)
            self.data.qpos[2] += ground.height(*np.meshgrid(x + near, y + near)).max()
        mujoco.mj_forward(m, self.data)
        self._rival_at = {}
        self.touched = False
        self.on_physics = None
        self.mode, self.mode_t = "Velocity", 0.0
        self.getup = None

    def _lowest(self, g):
        m, d = self.model, self.data
        mesh = m.geom_dataid[g]
        if mesh < 0:
            return d.geom_xpos[g, 2] - m.geom_rbound[g]
        v = m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
        return float((v @ d.geom_xmat[g].reshape(3, 3).T)[:, 2].min() + d.geom_xpos[g, 2])

    @property
    def rot(self):
        return self.data.xmat[self.pelvis].reshape(3, 3)

    @property
    def yaw(self):
        return math.atan2(self.rot[1, 0], self.rot[0, 0])

    @property
    def tilt(self):
        return math.acos(min(1.0, max(-1.0, self.rot[2, 2])))

    @property
    def gyro(self):
        return self.data.sensor("imu_gyro").data.copy()

    @property
    def velocity(self):
        """골반 기준 전진, 옆 속도."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        vx, vy = self.data.qvel[:2]
        return c * vx + s * vy, -s * vx + c * vy

    def move_rival(self, k, x, y, yaw=0.0, down=False):
        """down이면 앞으로 엎어진 자세로 둔다."""
        pos, quat, stride = gait()
        was = self._rival_at.get(k, (x, y, 0.0))
        moved = math.hypot(x - was[0], y - was[1])
        phase = was[2] + (moved if moved < 0.5 else 0.0)  # 나아간 만큼만 발을 옮긴다
        self._rival_at[k] = (x, y, phase)
        i = 0 if moved < 1e-4 else 1 + int(phase / stride * (len(pos) - 1)) % (len(pos) - 1)
        p, q = pos[i], quat[i]
        turn = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        base = np.array([x, y, 0.0])
        if down:
            p, base[2] = p - [0, 0, 0.7], 0.2
            tip = np.zeros(4)
            mujoco.mju_mulQuat(tip, turn, np.array([math.sqrt(.5), 0, math.sqrt(.5), 0]))
            turn = tip
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, turn)
        at = slice(k * self.links, (k + 1) * self.links)
        self.data.mocap_pos[at] = p @ rot.reshape(3, 3).T + base
        w, v = turn[0], turn[1:]
        self.data.mocap_quat[at] = np.column_stack([w * q[:, 0] - q[:, 1:] @ v,
                                                    w * q[:, 1:] + q[:, :1] * v + np.cross(v, q[:, 1:])])

    def scan(self, rng, noise=0.02, drop=0.03, rays=RAYS):
        """라이다 한 바퀴. 센서 좌표의 점(N, 3)을 돌려준다. rays로 일부만 쏠 수 있다.

        ponytail: 한 바퀴를 한순간에 찍는다. 실물은 0.1초 동안 돌므로 움직임 보정이 필요하다.
        로봇 자기 몸은 보지 않는다. 실물에서는 가까운 점을 지운다.
        """
        d, n = self.data, len(rays)
        rot = d.body("payload").xmat.reshape(3, 3)
        hit, dist = np.zeros(n, np.int32), np.zeros(n)
        mujoco.mj_multiRay(self.model, d, d.body("payload").xpos, (rays @ rot.T).ravel(),
                           np.array([q in (0, RIVAL) for q in range(6)], np.uint8), True, -1, hit, dist, None, n, 30.0)
        ok = (hit >= 0) & (rng.random(n) > drop)
        self.scan_hit = ok
        return rays[ok] * (dist[ok] + rng.normal(0, noise, ok.sum()))[:, None]

    def set_mode(self, mode):
        """K1의 모드 전환. 못 바꾸면 지금 모드에 남는다."""
        if mode == "MimicGetUp":
            self.getup = self.getup or GetUpPolicy()
            assert self.getup.joints == self.policy.joints
            if not self.getup.begin(self.rot):
                return False
        elif mode == "Velocity":
            self.policy.reset()
        self.mode, self.mode_t, self.from_q = mode, 0.0, self.data.qpos[self.qadr].copy()
        return True

    def _command(self, cmd):
        """지금 모드의 목표 관절각, 강성, 감쇠."""
        d, p = self.data, self.policy
        q, dq = d.qpos[self.qadr], d.qvel[self.vadr]
        if self.mode == "MimicGetUp" and self.getup.done:
            self.set_mode("Velocity")  # 끝나면 K1이 스스로 보행으로 돌아간다
        self.mode_t += p.dt
        if self.mode == "Velocity":
            return p(self.gyro, -self.rot[2], np.asarray(cmd, float), q, dq), p.kp, p.kd
        if self.mode == "MimicGetUp":
            g = self.getup
            return g(self.gyro, self.rot, q, dq), g.kp, g.kd
        if self.mode in ("ReadyPose", "ZeroPose"):
            goal = READY_Q if self.mode == "ReadyPose" else 0 * READY_Q
            return self.from_q + min(1.0, self.mode_t / 3.0) * (goal - self.from_q), READY_KP, READY_KD
        return q.copy(), np.zeros(len(q)), np.full(len(q), 3.0)  # Damping

    def step(self, cmd):
        """정책 한 주기(0.02초)."""
        d, p = self.data, self.policy
        target, kp, kd = self._command(cmd)
        for _ in range(self.substeps):
            torque = kp * (target - d.qpos[self.qadr]) - kd * d.qvel[self.vadr]
            d.ctrl[self.act] = np.clip(torque, -self.limit, self.limit)
            mujoco.mj_step(self.model, d)
            if self.on_physics:
                self.on_physics()
        self.touched = any(a in self.things or b in self.things for a, b in d.contact.geom[: d.ncon])
