"""실제 대회 경기장의 푹신한 잔디밭에서 K1 17대가 함께 달리는 Isaac Lab(Newton 물리) 장면.

  scripts/kros_isaac.sh                             창을 띄워 실시간으로 본다
  scripts/kros_isaac.sh --video runs/isaac.mp4      창 없이 영상으로 남긴다

MuJoCo 경주(k1_race/field.py)와 달리 17대가 모두 관절 물리와 보행 정책으로 걷고, 서로 실제로 부딪힌다.
길 고르기는 k1_race/pack.py의 규칙이다. 라이다, 추월 계획기, MPC는 여기에 없다. 그 시험은 MuJoCo에서 한다.
넘어진 로봇은 일어나지 않고, 바로 뒤에서 막힌 로봇은 멈춰 선다(옆걸음으로 비키게 하면 서로 부딪혀 더 넘어졌다).
"""
import argparse
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--video", type=Path)
parser.add_argument("--seconds", type=float, default=40)
parser.add_argument("--robots", type=int, default=17)
parser.add_argument("--speed", type=float, nargs=2, default=(0.8, 1.8))
parser.add_argument("--soft", type=float, help="땅의 강성. 0이면 단단하다")
parser.add_argument("--friction", type=float, default=0.4)
parser.add_argument("--policy", default=str(ROOT / "policies/k1_race_v1"))
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--follow", type=int, default=4, help="카메라가 따라갈 로봇")
args = parser.parse_args()
if args.video:
    os.environ.pop("DISPLAY", None)  # 창 없이 그린다. 화면 도구를 부르기 전에 지워야 한다

import isaaclab.sim as sim_utils
import isaaclab.terrains as terrain
import torch
import warp as wp
from isaaclab.app import launch_simulation
from isaaclab.assets import AssetBaseCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationContext
from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
from isaaclab.utils import configclass, instantiate
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonCollisionPipelineCfg, NewtonShapeCfg
from isaaclab_visualizers.newton import NewtonGLVisualizerCfg

from cyclo_lab.assets.robots.K1_rev3 import K1_REV3_INERTIA_TUNED_CFG
from k1_race import kros
from k1_race.mujoco_k1 import WalkPolicy
from k1_race.pack import LANES, ROW, Pack

DT, EVERY = 0.005, 4  # 물리 200Hz, 정책 50Hz
SOFT = kros.SOFT if args.soft is None else args.soft
LINE = kros.track()


def slot(k):
    """출발 격자. 0번이 맨 앞이다."""
    s = LINE.length - 1.0 - (k // 3) * ROW
    return s, LANES[k % 3]


def material(color):
    return sim_utils.PreviewSurfaceCfg(diffuse_color=color)


@configclass
class SceneCfg(InteractiveSceneCfg):
    ground = TerrainImporterCfg(
        prim_path="/World/ground", terrain_type="generator", collision_group=-1,
        terrain_generator=TerrainGeneratorCfg(
            size=kros.AREA, num_rows=1, num_cols=1, border_width=0.0, horizontal_scale=0.25, vertical_scale=0.005,
            slope_threshold=None, use_cache=False, seed=args.seed, sub_terrains={"lawn": terrain.HfRandomUniformTerrainCfg(
                noise_range=(-0.02, 0.02), noise_step=0.005, downsampled_scale=0.5)}),
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=args.friction, dynamic_friction=args.friction),
        visual_material=material((0.2, 0.42, 0.13)))
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=2000.0))

    def __post_init__(self):
        for k in range(args.robots):
            s, d = slot(k)
            x, y = LINE.to_xy(s, d)
            yaw = float(LINE.heading(s))
            start = K1_REV3_INERTIA_TUNED_CFG.init_state.replace(
                pos=(float(x), float(y), 0.84), rot=(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)),
                joint_pos={j: float(q) for j, q in zip(BRAINS[k].joints, BRAINS[k].default)})
            setattr(self, f"robot{k}", K1_REV3_INERTIA_TUNED_CFG.replace(
                prim_path=f"{{ENV_REGEX_NS}}/Robot{k}", init_state=start))
        for k, (x, y) in enumerate(kros.cone_xy()):
            setattr(self, f"cone{k}", AssetBaseCfg(
                prim_path=f"/World/cones/cone{k}",
                spawn=sim_utils.ConeCfg(radius=0.2, height=0.7, visual_material=material((1.0, 0.32, 0.05))),
                init_state=AssetBaseCfg.InitialStateCfg(pos=(float(x), float(y), 0.35))))
            # 이 물리 엔진은 원뿔 충돌을 모른다. 보이지 않는 원기둥으로 부딪힌다.
            setattr(self, f"post{k}", AssetBaseCfg(
                prim_path=f"/World/cones/post{k}",
                spawn=sim_utils.CylinderCfg(radius=0.15, height=0.7, visible=False,
                                            collision_props=sim_utils.CollisionPropertiesCfg()),
                init_state=AssetBaseCfg.InitialStateCfg(pos=(float(x), float(y), 0.35))))


BRAINS = [WalkPolicy(args.policy) for _ in range(args.robots)]


def soften(sim):
    """발 모양의 접촉을 꺼지는 땅으로 바꾼다. k1_race_tasks.SoftGround와 같은 방법이다."""
    from newton._src.solvers.mujoco.constants import SOLREF_MODE_RAW
    manager = sim.physics_manager
    model, solver = manager.get_model(), manager._solver
    owner, shapes = model.shape_body.numpy(), solver.mjc_geom_to_newton_shape.numpy()[0]
    feet = [g for g, q in enumerate(shapes) if q >= 0 and owner[q] >= 0
            and model.body_label[owner[q]].endswith("ankle_roll_link")]
    assert len(feet) >= 2 * args.robots, len(feet)
    value = torch.tensor([-SOFT, -1.4 * math.sqrt(SOFT)], device=sim.device)
    wp.to_torch(solver.mjw_model.geom_solref)[:, feet] = value
    at = torch.tensor(shapes[feet], device=sim.device, dtype=torch.long)
    wp.to_torch(model.mujoco.solref)[at] = value
    wp.to_torch(model.mujoco.solref_mode)[at] = SOLREF_MODE_RAW


def paint(sim):
    """화면 색. 재질 색이 뷰어에 제대로 넘어오지 않아 직접 칠한다."""
    model = sim.visualizers[0].backend.model
    color = wp.to_torch(model.shape_color)
    for i, name in enumerate(model.shape_label):
        if name == "shape_0":  # 잔디밭
            color[i] = torch.tensor([0.15, 0.32, 0.07], device=color.device)
        elif "/cones/" in name:
            color[i] = torch.tensor([1.0, 0.22, 0.02], device=color.device)


def run(sim, scene):
    n = args.robots
    robots = [scene[f"robot{k}"] for k in range(n)]
    # 관절은 이름으로 맞춘다. Isaac과 정책의 순서가 다르다.
    order = [robots[0].joint_names.index(j) for j in BRAINS[0].joints]
    pack = Pack(LINE, [slot(k) for k in range(n)], random.Random(args.seed), args.speed, fall_rate=0)
    begin, fallen, ahead = None, np.zeros(n, bool), np.zeros(n)
    last = pack.s.copy()
    viewer, film = sim.visualizers[0], None
    if args.video:
        args.video.parent.mkdir(parents=True, exist_ok=True)
    clock = time.time()

    def read(name):
        return torch.cat([getattr(r.data, name).torch for r in robots]).cpu().numpy().astype(float)

    for i in range(round(args.seconds / DT / EVERY)):
        t = i * DT * EVERY
        pos, quat = read("root_pos_w"), read("root_quat_w")
        gyro, down, q, dq = read("root_ang_vel_b"), read("projected_gravity_b"), read("joint_pos"), read("joint_vel")
        if not np.isfinite(q).all():
            raise RuntimeError(f"{t:.2f}초에 물리 계산이 튀었다")
        down /= np.linalg.norm(down, axis=1, keepdims=True)
        fallen |= down[:, 2] > -0.5
        yaw = np.arctan2(2 * (quat[:, 3] * quat[:, 2] + quat[:, 0] * quat[:, 1]),
                         1 - 2 * (quat[:, 1] ** 2 + quat[:, 2] ** 2))
        if i % 5 == 0:
            for k in range(n):
                pack.s[k], pack.d[k] = LINE.project(pos[k, :2])
            ahead += LINE.delta(pack.s, last)
            last = pack.s.copy()
            pack.down[fallen] = 9.0
            if t > 1.0:
                was = pack.s.copy(), pack.d.copy()
                pack.step(DT * EVERY * 5, 0.0, 99.0, 0.0)  # 규칙은 속도와 줄만 쓴다. 위치는 물리에서 온다
                pack.s[:], pack.d[:] = was
        goal = np.array([[0.0] * len(order)] * n)
        for k, brain in enumerate(BRAINS):
            look = LINE.to_xy(pack.s[k] + 1.2, pack.d[k] + np.clip(pack.lane[k] - pack.d[k], -0.4, 0.4))
            turn = math.atan2(look[1] - pos[k, 1], look[0] - pos[k, 0]) - yaw[k]
            turn = math.atan2(math.sin(turn), math.cos(turn))
            cmd = (pack.v[k] * max(0.3, math.cos(turn)), 0.0, float(np.clip(1.5 * turn, -1, 1)) * (pack.v[k] > 0.05))
            goal[k] = brain.default if fallen[k] else brain(gyro[k], down[k], np.array(cmd), q[k, order], dq[k, order])
        for r, g in zip(robots, torch.tensor(goal, dtype=torch.float32, device=sim.device)):
            r.actuators.target_command.set_position_index(value=g[None], joint_ids=order)
        for _ in range(EVERY):
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(DT)
        if i % 2 == 0:
            k = min(args.follow, n - 1)
            back = LINE.to_xy(pack.s[k] - 5.5, 0.0)
            begin = back if begin is None else begin + 0.08 * (back - begin)
            sim.set_camera_view([*begin, 3.2], [*pos[k, :2], 0.6])
            sim.render()
            if args.video:
                frame = np.ascontiguousarray(viewer.render_rgb_array()[..., :3])
                if film is None:
                    h, w = frame.shape[:2]
                    film = subprocess.Popen(
                        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                         "-r", "25", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(args.video)],
                        stdin=subprocess.PIPE)
                film.stdin.write(frame.tobytes())
            elif not sim.is_running():
                break
        if i % 250 == 249:
            print(f"{t + .02:5.1f}초 | 넘어짐 {fallen.sum()}/{n} | 나아간 거리 {ahead.min():.1f}~{ahead.max():.1f}m | "
                  f"실제 시간의 {t / (time.time() - clock):.2f}배", flush=True)
    if film:
        film.stdin.close()
        film.wait()
    print(f"끝: {n}대 중 서 있음 {n - fallen.sum()}, 나아간 거리 {np.round(ahead, 1).tolist()}", flush=True)


def main():
    launch = argparse.Namespace(headless=bool(args.video), device="cuda:0")
    physics = NewtonCfg(
        solver_cfg=MJWarpSolverCfg(njmax=400 * args.robots, nconmax=80 * args.robots, cone="pyramidal", impratio=1.0,
                                   integrator="implicitfast", use_mujoco_contacts=False),
        collision_cfg=NewtonCollisionPipelineCfg(max_triangle_pairs=1_000_000), num_substeps=2,
        load_visual_shapes=True, default_shape_cfg=NewtonShapeCfg(margin=0.0, ke=160000.0, kd=1100.0))
    cfg = sim_utils.SimulationCfg(dt=DT, device="cuda:0", physics=physics, visualizer_cfgs=[NewtonGLVisualizerCfg(
        window_width=1280, window_height=720, headless=bool(args.video))])
    with launch_simulation(cfg, launch):
        sim = SimulationContext(cfg)
        scene = instantiate(SceneCfg(num_envs=1, env_spacing=0.0))
        sim.reset()
        if SOFT:
            soften(sim)
        paint(sim)
        run(sim, scene)


if __name__ == "__main__":
    main()
