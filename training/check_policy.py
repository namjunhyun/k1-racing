"""공식 배포 정책(walk_natural)을 학습 환경에서 걷게 한다. 환경과 물리가 맞는지 가려내는 시험.

  python training/check_policy.py <과제> [전진 속도]
"""
import argparse
import sys

import cyclo_lab  # noqa: F401
import gymnasium as gym
import k1_race_tasks  # noqa: F401
import numpy as np
import torch
from cyclo_lab.assets.robots.K1_rev3 import K1_REV3_INERTIA_TUNED_CFG
from isaaclab.app import launch_simulation
from isaaclab_tasks.utils import resolve_task_config

from k1_race.mujoco_k1 import WalkPolicy

N = 8
args = argparse.Namespace(headless=True, device="cuda:0", enable_cameras=False, visualizer=None)
task, speed = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 0.8
sys.argv = sys.argv[:1]
cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = N
cfg.terminations.base_contact = None
cfg.scene.robot.actuators = K1_REV3_INERTIA_TUNED_CFG.actuators
cfg.events.push_robot = None
with launch_simulation(cfg, args):
    env = gym.make(task, cfg=cfg).unwrapped
    env.reset()
    robot = env.scene["robot"]
    walkers = [WalkPolicy() for _ in range(N)]
    order = [robot.joint_names.index(j) for j in walkers[0].joints]
    start = robot.data.root_pos_w.torch.clone()
    for i in range(300):
        d = robot.data
        w, g = d.root_ang_vel_b.torch.cpu().numpy(), d.projected_gravity_b.torch.cpu().numpy()
        q, dq = d.joint_pos.torch.cpu().numpy()[:, order], d.joint_vel.torch.cpu().numpy()[:, order]
        want = np.zeros((N, len(order)), np.float32)
        for k, p in enumerate(walkers):
            want[k, order] = p(w[k], g[k], (speed, 0, 0), q[k], dq[k])
        env.step((torch.tensor(want, device=env.device) - d.default_joint_pos.torch) / 0.25)
        if i % 50 == 49:
            up = -d.projected_gravity_b.torch[:, 2]
            print("step", i + 1, "서 있는 수", int((up > 0.8).sum()), "/", N, "골반 높이",
                  round(float(d.root_pos_w.torch[:, 2].mean()), 2), "평균 이동",
                  round(float((d.root_pos_w.torch - start)[:, :2].norm(dim=1).mean()), 2), flush=True)
    env.close()
