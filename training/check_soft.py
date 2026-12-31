"""땅의 강성마다 발이 얼마나 꺼지고 정책이 버티는지 잰다.

  scripts/train_k1.sh 와 같은 환경에서: python training/check_soft.py <정책 폴더> <전진 속도>
"""
import argparse
import sys

import cyclo_lab  # noqa: F401
import gymnasium as gym
import isaaclab.terrains as terrain
import k1_race_tasks as tasks
import numpy as np
import torch
from isaaclab.app import launch_simulation
from isaaclab_tasks.utils import resolve_task_config

from k1_race.mujoco_k1 import WalkPolicy

STIFF, EACH = (2770, 300, 150, 80, 50, 35, 25), 6
policy, speed = sys.argv[1], float(sys.argv[2])
sys.argv = sys.argv[:1]
cfg, _ = resolve_task_config("K1-Race-Grass-v0", "rsl_rl_cfg_entry_point")
n = cfg.scene.num_envs = len(STIFF) * EACH
cfg.scene.terrain.terrain_generator = tasks.GROUND.replace(sub_terrains={
    "flat": terrain.HfRandomUniformTerrainCfg(noise_range=(-0.005, 0.005), noise_step=0.005, downsampled_scale=0.4)})
cfg.terminations.base_contact = cfg.events.push_robot = None
cfg.events.soft_ground.interval_range_s = (1e6, 1e6)
cfg.observations.policy.enable_corruption = False
args = argparse.Namespace(headless=True, device="cuda:0", enable_cameras=False, visualizer=None)
with launch_simulation(cfg, args):
    env = gym.make("K1-Race-Grass-v0", cfg=cfg).unwrapped
    env.reset()
    soft = env.event_manager.get_term_cfg("soft_ground").func
    ids = torch.arange(n, device=env.device)
    k = torch.tensor(STIFF, device=env.device, dtype=torch.float).repeat_interleave(EACH)
    for foot in (0, 1):
        soft.set(ids, foot, k, 0.7 * torch.ones_like(k))
    robot, walkers = env.scene["robot"], [WalkPolicy(policy) for _ in range(n)]
    order = [robot.joint_names.index(j) for j in walkers[0].joints]
    feet = [robot.body_names.index(f"{s}_ankle_roll_link") for s in ("left", "right")]
    low, start = [], None
    for i in range(400):
        d = robot.data
        w, g = d.root_ang_vel_b.torch.cpu().numpy(), d.projected_gravity_b.torch.cpu().numpy()
        q, dq = d.joint_pos.torch.cpu().numpy()[:, order], d.joint_vel.torch.cpu().numpy()[:, order]
        want = np.zeros((n, len(order)), np.float32)
        v = 0.0 if i < 100 else min(speed, 1.0 * (i - 100) * 0.02)
        for j, p in enumerate(walkers):
            want[j, order] = p(w[j], g[j] / np.linalg.norm(g[j]), (v, 0, 0), q[j], dq[j])
        env.step((torch.tensor(want, device=env.device) - d.default_joint_pos.torch) / 0.25)
        z = d.body_pos_w.torch[:, feet, 2]
        if i == 99:
            stand, start = z.mean(1).cpu().numpy(), d.root_pos_w.torch.clone()
        if i > 200:
            low.append(z.amin(1).cpu().numpy())
    up = (d.projected_gravity_b.torch[:, 2] < -7).cpu().numpy() if g[0, 2] < -2 else (g[:, 2] < -0.7)
    far = (d.root_pos_w.torch - start)[:, :2].norm(dim=1).cpu().numpy()
    low = np.quantile(low, 0.05, axis=0)
    for a in range(len(STIFF)):
        r = slice(a * EACH, (a + 1) * EACH)
        print(f"강성 {STIFF[a]:6d} : 설 때 꺼짐 {100 * np.median(stand[:EACH]) - 100 * np.median(stand[r]):5.1f}cm, "
              f"걸을 때 {100 * np.median(low[:EACH]) - 100 * np.median(low[r]):5.1f}cm, 서 있는 수 {up[r].sum()}/{EACH}, "
              f"이동 {np.median(far[r]):.1f}m", flush=True)
    env.close()
