"""무작위 동작(크기는 두 번째 인자)을 줄 때 몸통이 언제, 어떤 자세에서 닿는지 본다. 넘어짐 판정 확인용."""
import sys

import cyclo_lab  # noqa: F401
import gymnasium as gym
import k1_race_tasks  # noqa: F401
import torch
from isaaclab.app import launch_simulation
from isaaclab_tasks.utils import resolve_task_config
import argparse

args = argparse.Namespace(headless=True, device="cuda:0", enable_cameras=False, visualizer=None)
task = sys.argv[1]
sys.argv_std = sys.argv[2] if len(sys.argv) > 2 else 1.0
N = 64
sys.argv = sys.argv[:1]
cfg, _ = resolve_task_config(task, "rsl_rl_cfg_entry_point")
cfg.scene.num_envs = N
cfg.terminations.base_contact = None
with launch_simulation(cfg, args):
    env = gym.make(task, cfg=cfg).unwrapped
    env.reset()
    sensor, robot = env.scene["contact_forces"], env.scene["robot"]
    std = float(sys.argv_std)
    names = list(sensor.body_names)
    base = [names.index("pelvis"), names.index("torso_link")]
    seen = torch.zeros(N, dtype=torch.bool, device=env.device)
    for i in range(60):
        env.step(std * torch.randn(N, env.action_manager.total_action_dim, device=env.device))
        f = sensor.data.net_forces_w.torch.norm(dim=-1)
        new = (f[:, base] > 1).any(1) & ~seen
        seen |= new
        if new.any():
            up = robot.data.root_pos_w.torch[new, 2] - env.scene.env_origins[new, 2]
            hit = {n: int(v) for n, v in zip(names, (f[new] > 1).sum(0)) if v and "ankle" not in n}
            print("step", i, "new", int(new.sum()), "pelvis z", round(float(up.mean()), 2), hit, flush=True)
    print("step end", "base contact so far", int(seen.sum()), "of", N)
    env.close()
