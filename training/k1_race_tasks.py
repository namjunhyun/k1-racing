"""대회장용 K1 보행 학습 과제. ROBOTIS cyclo_lab의 K1 Rev.3 평지 과제에서 땅과 짐만 바꾼다.

공식 과제는 평지와 고정 마찰(0.8/0.6)로만 배운다. 여기서는 요철, 경사, 낮은 마찰, 라이다 무게를 넣는다.
정책은 땅을 보지 못하고 몸의 감각만 쓴다. K1에 올라가는 관측이 그것뿐이다.

ponytail: 땅은 단단하다. 발이 빠지고 다져지는 눈은 흉내 내지 못하므로 실제 눈에서 따로 시험한다.
"""
import sys

import gymnasium as gym
import isaaclab.terrains as terrain
import torch
from isaaclab.managers import CurriculumTermCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.utils import configclass
from isaaclab_tasks.core.velocity.velocity_env_cfg import MySceneCfg, RoughPhysicsCfg

import cyclo_lab.manager_based.locomotion.velocity.mdp as mdp
from cyclo_lab.manager_based.locomotion.velocity.config.k1_rev3.agents.rsl_rl_ppo_cfg import K1Rev3FlatPPORunnerCfg
from cyclo_lab.manager_based.locomotion.velocity.config.k1_rev3.flat_env_cfg import K1Rev3FlatEnvCfg

GROUND = TerrainGeneratorCfg(
    size=(8.0, 8.0), border_width=10.0, num_rows=8, num_cols=12, horizontal_scale=0.1, vertical_scale=0.005,
    slope_threshold=0.75, use_cache=False, curriculum=True,
    sub_terrains={
        "flat": terrain.MeshPlaneTerrainCfg(proportion=0.2),
        "bumps_small": terrain.HfRandomUniformTerrainCfg(
            proportion=0.25, noise_range=(-0.02, 0.02), noise_step=0.005, downsampled_scale=0.3, border_width=0.25),
        "bumps_big": terrain.HfRandomUniformTerrainCfg(
            proportion=0.25, noise_range=(-0.045, 0.045), noise_step=0.005, downsampled_scale=0.4, border_width=0.25),
        "slope": terrain.HfPyramidSlopedTerrainCfg(
            proportion=0.15, slope_range=(0.0, 0.2), platform_width=2.0, border_width=0.25),
        "waves": terrain.HfWaveTerrainCfg(
            proportion=0.15, amplitude_range=(0.0, 0.08), num_waves=3, border_width=0.25),
    },
)


def swing_foot_clearance(env, asset_cfg, target_height, std, tanh_mult):
    """움직이는 발을 디딘 발보다 target_height만큼 들게 한다.

    공식 보상은 세계 좌표 높이를 써서 땅이 0이 아닌 곳에서는 뜻이 달라진다.
    """
    data = env.scene[asset_cfg.name].data
    z = data.body_pos_w.torch[:, asset_cfg.body_ids, 2]
    error = torch.square(z - z.min(dim=1, keepdim=True).values - target_height)
    moving = torch.tanh(tanh_mult * torch.norm(data.body_lin_vel_w.torch[:, asset_cfg.body_ids, :2], dim=2))
    # 가장 낮은 발은 디딘 발이므로 세지 않는다.
    moving = moving * (z > z.min(dim=1, keepdim=True).values)
    return torch.exp(-torch.sum(error * moving, dim=1) / std)


def raise_top_speed(env, env_ids, limit, step=0.1, enough=0.7):
    """전진 속도를 잘 따라오면 최고 속도 명령을 조금씩 올린다.

    학습을 시작할 때 내보내는 sim2real.yaml에는 처음 범위가 적힌다. 배포 전에 실제 도달한 값으로 고친다.
    """
    speed = env.command_manager.get_term("base_velocity").cfg.ranges
    if env.common_step_counter % env.max_episode_length == 0 and env.common_step_counter > 0:
        name = "track_lin_vel_xy_exp"
        got = torch.mean(env.reward_manager._episode_sums[name][env_ids]) / env.max_episode_length_s
        if got > enough * env.reward_manager.get_term_cfg(name).weight:
            speed.lin_vel_x = (speed.lin_vel_x[0], min(limit, speed.lin_vel_x[1] + step))
    return speed.lin_vel_x[1]


@configclass
class K1RaceGroundEnvCfg(K1Rev3FlatEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # 땅. 접촉 설정은 Isaac Lab 공식 험지 과제의 것을 쓴다.
        self.sim.physics = RoughPhysicsCfg()
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = GROUND
        self.scene.terrain.max_init_terrain_level = 2
        self.curriculum.terrain_levels = CurriculumTermCfg(func=mdp.terrain_levels_vel)
        self.scene.height_scanner = MySceneCfg(num_envs=1, env_spacing=1.0).height_scanner.replace(
            prim_path="{ENV_REGEX_NS}/Robot/torso_link", update_period=self.decimation * self.sim.dt)
        scan = SceneEntityCfg("height_scanner")
        # 땅 높이는 학습 때 평가자(critic)만 본다.
        self.observations.critic.height_scan = ObservationTermCfg(
            func=mdp.height_scan, params={"sensor_cfg": scan}, clip=(-1.0, 1.0))
        self.rewards.base_height.params["sensor_cfg"] = scan
        self.rewards.feet_clearance.func = swing_foot_clearance
        self.rewards.feet_clearance.params["target_height"] = 0.08

        # 미끄러움: 눈과 얼음부터 마른 바닥까지
        friction = self.events.physics_material.params
        friction["static_friction_range"], friction["dynamic_friction_range"] = (0.12, 1.0), (0.1, 0.9)
        friction["make_consistent"] = True
        # 라이다, 안테나, 배선과 모델 오차
        self.events.add_base_mass.params["mass_distribution_params"] = (-1.0, 4.0)
        self.events.push_robot.interval_range_s = (6.0, 12.0)

        speed = self.commands.base_velocity.ranges
        speed.lin_vel_x, speed.lin_vel_y, speed.ang_vel_z = (-0.5, 1.5), (-0.3, 0.3), (-1.0, 1.0)
        self.curriculum.top_speed = CurriculumTermCfg(func=raise_top_speed, params={"limit": 2.5})


@configclass
class K1RaceGroundPPOCfg(K1Rev3FlatPPORunnerCfg):
    experiment_name = "k1_race_ground"


gym.register(
    id="K1-Race-Ground-v0", entry_point="isaaclab.envs:ManagerBasedRLEnv", disable_env_checker=True,
    kwargs={"env_cfg_entry_point": K1RaceGroundEnvCfg, "rsl_rl_cfg_entry_point": K1RaceGroundPPOCfg},
)


def register():
    """train.py --external_callback k1_race_tasks.register 로 부른다."""
    return sys.argv[1:]
