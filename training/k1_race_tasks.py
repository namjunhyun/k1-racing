"""대회장용 K1 보행 학습 과제. ROBOTIS cyclo_lab의 K1 Rev.3 평지 과제에서 땅과 짐만 바꾼다.

공식 과제는 평지와 고정 마찰(0.8/0.6)로만 배운다. 여기서는 요철, 경사, 낮은 마찰, 라이다 무게를 넣는다.
처음부터 배우지 않는다. ROBOTIS가 배포한 보행 정책(walk_natural)을 불러와 이어서 배운다. 그래서 관절 값,
관측 순서와 크기, 걸음 박자가 배포본과 똑같고, 배운 정책은 배포본의 sim2real.yaml에 그대로 끼울 수 있다.
정책은 땅을 보지 못하고 몸의 감각만 쓴다. K1에 올라가는 관측이 그것뿐이다.

K1-Race-Grass-v0은 앞서 배운 정책에서 이어 배운다. 거의 평평하지만 숨은 구덩이가 있고, 발이 꺼지는 풀밭이다.

ponytail: 꺼지는 땅은 스프링과 감쇠기다. 밟으면 다져져 자국이 남는 눈은 흉내 내지 못하므로 실제 눈에서 따로 시험한다.
"""
import math
import sys
from pathlib import Path

import gymnasium as gym
import isaaclab.terrains as terrain
import numpy as np
import torch
import warp as wp
import yaml
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import CurriculumTermCfg, EventTermCfg, ManagerTermBase, ObservationTermCfg, RewardTermCfg, SceneEntityCfg, TerminationTermCfg
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.terrains.height_field.utils import height_field_to_mesh
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlPpoAlgorithmCfg
from isaaclab_tasks.core.velocity.velocity_env_cfg import MySceneCfg, RoughPhysicsCfg
from newton._src.solvers.mujoco.constants import SOLREF_MODE_RAW
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel

import cyclo_lab.manager_based.locomotion.velocity.mdp as mdp
from cyclo_lab.assets.robots.K1_rev3 import K1_REV3_INERTIA_TUNED_CFG
from cyclo_lab.manager_based.locomotion.velocity.config.k1_rev3.agents.rsl_rl_ppo_cfg import K1Rev3FlatPPORunnerCfg
from cyclo_lab.manager_based.locomotion.velocity.config.k1_rev3.flat_env_cfg import K1Rev3FlatEnvCfg

OFFICIAL = (Path(__file__).resolve().parent.parent
            / "external/ai_sapiens/ai_sapiens_sim2real/assets/k1/locomotion/velocity/walk_natural")
DEPLOY = yaml.safe_load((OFFICIAL / "params/sim2real.yaml").read_text())
HISTORY = 5
CRITIC_LR = 1e-3
WARMUP = 40 * 44  # 정책을 묶어 두는 호출 수. 한 회차에 걷기 24번, 갱신 20번 부른다


class OfficialActor(MLPModel):
    """공식 정책의 가중치로 시작하는 망."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        import onnx
        from onnx import numpy_helper

        graph = onnx.load(str(OFFICIAL / "exported/policy.onnx")).graph
        saved = {w.name.replace("actor.", ""): torch.tensor(numpy_helper.to_array(w)) for w in graph.initializer}
        self.mlp.load_state_dict(saved)  # 크기나 이름이 다르면 여기서 멈춘다
        # 관측은 항목별로 5번씩 쌓여 오는데, 공식 망은 시간별로 묶어서 받는다.
        sizes, order, at = [len(t["scale"]) for t in DEPLOY["observations"].values()], [], [0]
        for n in sizes:
            at.append(at[-1] + HISTORY * n)
        for step in range(HISTORY):
            for start, n in zip(at, sizes):
                order += range(start + step * n, start + (step + 1) * n)
        self.register_buffer("order", torch.tensor(order), persistent=False)
        # 점수 예측망은 백지에서 시작한다. 그 채점으로 바로 갱신하면 한 번 만에 못 걷게 되므로 처음에는 묶어 둔다.
        # 기울기를 0으로 채우면 Adam이 기억했다가 풀리는 순간 크게 튄다. 아예 기울기를 만들지 않는다.
        self.calls = 0
        self.requires_grad_(False)

    def forward(self, *args, **kw):
        self.calls += 1
        if self.calls == WARMUP:
            self.requires_grad_(True)
        return super().forward(*args, **kw)

    def get_latent(self, obs, masks=None, hidden_state=None):
        return super().get_latent(obs, masks, hidden_state)[..., self.order]


class TwoRateAdam(torch.optim.Adam):
    """정책은 PPO가 정한 작은 폭으로, 점수 예측망은 늘 CRITIC_LR로 갱신한다."""

    def step(self, closure=None):
        self.param_groups[1]["lr"] = CRITIC_LR
        return super().step(closure)


class FineTunePPO(PPO):
    """폭을 같이 쓰면 정책을 지키려 줄인 폭(1e-5) 때문에 점수 예측이 뒤처지고, 틀린 채점으로 정책이 서서히 나빠진다."""

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.optimizer = TwoRateAdam([{"params": list(self.actor.parameters())},
                                      {"params": list(self.critic.parameters())}], lr=self.learning_rate)


def _smoothstep(v):
    v = v.clamp(0.0, 1.0)
    return v * v * (3 - 2 * v)


class GaitPhase(ManagerTermBase):
    """느리게 걸을 때 발 박자를 알려 주는 공식 관측. k1_race.mujoco_k1.GaitClock과 같은 계산이다."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.p = DEPLOY["observations"]["gait_phase"]["params"]
        self.phase, self.on = torch.zeros(self.num_envs, device=self.device), torch.zeros(self.num_envs, device=self.device)
        self.first = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.phase[ids], self.on[ids], self.first[ids] = self.p["reset_phase"], 0.0, True

    def __call__(self, env):
        p, a, cmd = self.p, self.p["activation_region"], env.command_manager.get_command("base_velocity")
        planar, yaw, side = cmd[:, :2].norm(dim=1), cmd[:, 2].abs(), cmd[:, 1].abs()
        stand = p["stand_command_norm_plus_yaw_threshold"]
        target = (_smoothstep((planar + yaw - stand) / a["moving_fade_width"])
                  * _smoothstep((a["planar_max"] - planar) / a["planar_fade_width"])
                  * _smoothstep((a["yaw_max"] - yaw) / a["yaw_fade_width"])
                  * _smoothstep((a["lateral_max"] - side) / a["lateral_fade_width"]))
        rise = 1 - math.exp(-env.step_dt / a["activation_rise_tau"])
        go = ~self.first
        self.on = torch.where(go, torch.minimum(self.on + rise * (target - self.on), target), self.on)
        self.phase = torch.where(go, (self.phase + env.step_dt / p["periods"][0]) % 1.0, self.phase)
        self.first[:] = False
        out = []
        for offset in p["offsets"]:
            angle = 2 * math.pi * ((self.phase + offset) % 1.0)
            out += [angle.sin(), angle.cos()]
        out += [torch.full_like(self.phase, r) for r in p["swing_ratios"] * 2]
        return torch.stack(out, 1) * (self.on * (planar + yaw > stand))[:, None]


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


def runaway(env):
    """물리 계산이 튄 로봇. K1 관절의 최고 속도는 21rad/s이므로 정상에서는 걸리지 않는다."""
    d = env.scene["robot"].data
    fast = (d.joint_vel.torch.abs().amax(1) > 80) | (d.root_lin_vel_w.torch.norm(dim=1) > 10)
    return fast | ~torch.isfinite(d.joint_vel.torch).all(1)


def raise_top_speed(env, env_ids, limit, step=0.1, enough=0.7):
    """전진 속도를 잘 따라오면 최고 속도 명령을 조금씩 올린다.

    배포할 때 sim2real.yaml의 속도 범위를 실제로 도달한 값으로 고친다.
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
        # 관절 힘과 기본 자세. 공개된 보행 과제는 옛 값(발목 강성 20)이고, 배포된 정책은 이 값(76)을 쓴다.
        tuned = K1_REV3_INERTIA_TUNED_CFG
        self.scene.robot.actuators = tuned.actuators
        self.scene.robot.init_state = tuned.init_state.replace(
            joint_pos={k: v["default_position"] for k, v in DEPLOY["joint_properties"].items()})
        self.rewards.base_height.params["target_height"] = 0.77  # 이 자세로 공식 정책이 걸을 때 잰 높이
        # 공식 정책의 관측. 순서와 크기가 다르면 불러온 가중치가 뜻을 잃는다.
        for group in (self.observations.policy, self.observations.critic):
            group.base_ang_vel.scale, group.joint_vel.scale = 0.2, 0.05
            group.gait_phase = ObservationTermCfg(func=GaitPhase)
            group.base_ang_vel.clip, group.joint_vel.clip = (-20.0, 20.0), (-60.0, 60.0)
        self.export_sim2real_cfg = False  # 배포본의 sim2real.yaml을 쓴다
        # 땅. 접촉 설정은 Isaac Lab 공식 험지 과제의 것을 쓴다.
        self.sim.physics = RoughPhysicsCfg()
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.terrain_generator = GROUND
        self.scene.terrain.max_init_terrain_level = 2
        self.curriculum.terrain_levels = CurriculumTermCfg(func=mdp.terrain_levels_vel)
        self.scene.height_scanner = MySceneCfg(num_envs=1, env_spacing=1.0).height_scanner.replace(
            prim_path="{ENV_REGEX_NS}/Robot/Geometry/pelvis/torso_link", update_period=self.decimation * self.sim.dt)
        scan = SceneEntityCfg("height_scanner")
        # 땅 높이는 학습 때 평가자(critic)만 본다.
        self.observations.critic.height_scan = ObservationTermCfg(
            func=mdp.height_scan, params={"sensor_cfg": scan}, clip=(-1.0, 1.0))
        self.rewards.base_height.params["sensor_cfg"] = scan
        self.rewards.feet_clearance.func = swing_foot_clearance
        self.rewards.feet_clearance.params["target_height"] = 0.08

        # 벌점 합이 상점보다 크면 일찍 끝내는 쪽이 이득이 된다. 살아서 빨리 걷는 쪽이 항상 이득이 되게 맞춘다.
        self.rewards.track_lin_vel_xy_exp.weight = 2.0
        self.rewards.alive.weight = 0.5
        self.rewards.action_rate_l2.weight = -0.05
        # 이 물리 엔진은 중력 벡터를 단위 길이가 아닌 9.81로 준다. 제곱하는 벌점이라 96배가 되므로 되돌린다.
        self.rewards.feet_orientation_l2.weight = -0.2 / 9.81**2
        self.rewards.joint_deviation_arm_lateral.weight *= 0.25
        # 공식 걸음은 1.8m/s부터 발목이 모터 최고 속도(11.5rad/s)를 넘는다. 실물이 낼 수 있는 걸음으로 빨라지게 한다.
        self.rewards.dof_vel_limits = RewardTermCfg(func=mdp.joint_vel_limits, weight=-1.0, params={"soft_ratio": 0.9})

        # 미끄러움: 눈과 얼음부터 마른 바닥까지
        friction = self.events.physics_material.params
        friction["static_friction_range"], friction["dynamic_friction_range"] = (0.12, 1.0), (0.1, 0.9)
        friction["make_consistent"] = True
        # 라이다, 안테나, 배선과 모델 오차
        self.events.add_base_mass.params["mass_distribution_params"] = (-1.0, 4.0)
        self.events.push_robot.interval_range_s = (6.0, 12.0)

        # 공식 조건(몸통 접촉)은 선 채로 팔이 몸통에 스쳐도 끝난다. 그러면 일부러 빨리 끝내는 법을 배운다.
        self.terminations.base_contact = TerminationTermCfg(func=mdp.bad_orientation, params={"limit_angle": 1.0})
        self.terminations.runaway = TerminationTermCfg(func=runaway)

        speed = self.commands.base_velocity.ranges
        speed.lin_vel_x, speed.lin_vel_y, speed.ang_vel_z = (-0.5, 1.5), (-0.3, 0.3), (-1.0, 1.0)
        self.curriculum.top_speed = CurriculumTermCfg(func=raise_top_speed, params={"limit": 2.5})


@height_field_to_mesh
def hidden_holes(difficulty, cfg):
    """잔 요철이 있는 평지에 드문드문 파인 구덩이. 폭 20~60cm, 어려울수록 깊고 많다."""
    n, m = int(cfg.size[0] / cfg.horizontal_scale), int(cfg.size[1] / cfg.horizontal_scale)
    z = np.random.uniform(-cfg.noise, cfg.noise, (n, m))
    x, y = np.meshgrid(np.arange(n), np.arange(m), indexing="ij")
    for _ in range(int(cfg.size[0] * cfg.size[1] * (0.3 + 0.7 * difficulty))):
        r = np.random.uniform(0.1, 0.3) / cfg.horizontal_scale
        edge = np.random.uniform(0.3, 2.0)  # 가장자리 폭 [칸]. 급한 것과 완만한 것을 섞는다
        depth = np.random.uniform(0.3, 1.0) * (cfg.depth[0] + difficulty * (cfg.depth[1] - cfg.depth[0]))
        away = np.hypot(x - np.random.uniform(0, n), y - np.random.uniform(0, m))
        z = np.minimum(z, z - depth * np.clip((r - away) / edge + 1, 0, 1))
    z = np.rint(z / cfg.vertical_scale).astype(np.int16)
    mid = z[n // 2 - 5:n // 2 + 5, m // 2 - 5:m // 2 + 5].max() * cfg.vertical_scale
    return z, np.array([cfg.size[0] / 2, cfg.size[1] / 2, mid])


@configclass
class HiddenHolesCfg(terrain.HfTerrainBaseCfg):
    function = hidden_holes
    noise: float = 0.01
    depth: tuple[float, float] = (0.03, 0.12)


GRASS = GROUND.replace(sub_terrains={
    "flat": terrain.MeshPlaneTerrainCfg(proportion=0.15),
    "lawn": GROUND.sub_terrains["bumps_small"].replace(proportion=0.3, noise_range=(-0.025, 0.025)),
    "holes": HiddenHolesCfg(proportion=0.35, border_width=0.25),
    "rough": GROUND.sub_terrains["bumps_big"].replace(proportion=0.1, noise_range=(-0.06, 0.06)),
    "slope": GROUND.sub_terrains["slope"].replace(proportion=0.05),
    "waves": GROUND.sub_terrains["waves"].replace(proportion=0.05),
})


class SoftGround(ManagerTermBase):
    """발밑 땅의 단단함을 로봇마다, 발마다 다르게 하고 걷는 중에도 바꾼다.

    발 모양의 solref에 (-강성, -감쇠)를 직접 넣는다. 단위는 가속도 기준[1/s^2, 1/s]이고, 음수인 쪽이 땅의 값보다 앞선다.
    꺼지는 깊이는 training/check_soft.py로 잰다. 디딘 발을 바꾸면 땅이 솟구치므로 든 발만 바꾼다.
    """

    HARD = 2770.0  # MuJoCo 기본 접촉(시간 상수 0.02초, 감쇠비 1)과 같은 단단함

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.contact, self.solref = env.scene["contact_forces"], None

    def _find(self):
        """물리 엔진은 이 항목이 만들어진 뒤에 켜지므로 처음 쓸 때 찾는다."""
        manager = self._env.sim.physics_manager
        model, solver = manager.get_model(), manager._solver
        owner, shapes = model.shape_body.numpy(), solver.mjc_geom_to_newton_shape.numpy()
        names = [model.body_label[owner[q]] if q >= 0 and owner[q] >= 0 else "" for q in shapes[0]]
        feet = [f"{side}_ankle_roll_link" for side in ("left", "right")]
        self.geoms = [[g for g, name in enumerate(names) if name.endswith(foot)] for foot in feet]
        assert all(self.geoms), names
        self.solref = wp.to_torch(solver.mjw_model.geom_solref)
        assert self.solref.shape[0] == self.num_envs
        # 엔진은 마찰 등이 바뀔 때마다 원본에서 접촉 설정을 다시 쓴다. 원본도 직접 지정(RAW)으로 바꾸고 같이 고친다.
        self.shapes = torch.tensor(shapes, device=self.device, dtype=torch.long)
        self.source = wp.to_torch(model.mujoco.solref)
        mode = wp.to_torch(model.mujoco.solref_mode)
        for g in sum(self.geoms, []):
            self.source[self.shapes[:, g]] = self.solref[:, g]
            mode[self.shapes[:, g]] = SOLREF_MODE_RAW
        self.feet = [self.contact.body_names.index(b) for b in feet]

    def set(self, env_ids, foot, stiffness, ratio):
        """ratio: 감쇠비. 클수록 튀지 않고 천천히 꺼진다."""
        if self.solref is None:
            self._find()
        for g in self.geoms[foot]:
            self.solref[env_ids, g] = self.source[self.shapes[env_ids, g]] = torch.stack(
                (-stiffness, -2 * ratio * stiffness.sqrt()), 1)

    def __call__(self, env, env_ids, softest, share, ratio):
        if self.solref is None:
            self._find()
        level = env.scene.terrain.terrain_levels[env_ids] / (env.scene.terrain.max_terrain_level - 1)
        air = self.contact.data.net_forces_w.torch[env_ids][:, self.feet].norm(dim=2) < 1.0
        n = len(env_ids)
        for foot in (0, 1):
            # 로봇의 share만큼은 꺼지는 땅에서 산다. 나머지는 늘 단단하다.
            soft = env_ids % 100 < share * 100
            u = torch.rand(n, device=self.device) * (0.4 + 0.6 * level) * soft
            k = self.HARD * (softest / self.HARD) ** u
            z = 1 + (torch.rand(n, device=self.device) * (ratio[1] - ratio[0]) + ratio[0] - 1) * soft
            ids = air[:, foot]
            self.set(env_ids[ids], foot, k[ids], z[ids])


@configclass
class K1RaceGrassEnvCfg(K1RaceGroundEnvCfg):
    """거의 평평하지만 발이 푹 꺼지는 풀밭과 눈."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.terrain.terrain_generator = GRASS
        self.events.soft_ground = EventTermCfg(
            func=SoftGround, mode="interval", interval_range_s=(0.3, 2.0),
            params={"softest": 35.0, "share": 0.6, "ratio": (0.7, 2.0)})
        self.commands.base_velocity.ranges.lin_vel_x = (-0.5, 2.0)
        self.curriculum.top_speed.params["limit"] = 3.0


@configclass
class K1RaceGroundPPOCfg(K1Rev3FlatPPORunnerCfg):
    experiment_name = "k1_race_ground"
    actor = RslRlMLPModelCfg(
        class_name="k1_race_tasks:OfficialActor", hidden_dims=[512, 256, 128], activation="elu",
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.25))
    critic = RslRlMLPModelCfg(hidden_dims=[512, 256, 128], activation="elu")
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="k1_race_tasks:FineTunePPO",
        value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=0.002, num_learning_epochs=5,
        num_mini_batches=4, learning_rate=5.0e-5, schedule="adaptive", gamma=0.99, lam=0.95, desired_kl=0.008,
        max_grad_norm=1.0)


class RaceEnv(ManagerBasedRLEnv):
    """물리가 튄 로봇의 점수와 관측이 학습 전체를 망치지 않게 자른다. 정상 점수는 한 걸음에 -5~1이다."""

    def step(self, action):
        obs, reward, *rest = super().step(action)
        obs = {k: v.nan_to_num(0.0, 0.0, 0.0).clamp(-100, 100) for k, v in obs.items()}
        return obs, reward.nan_to_num(0.0, 0.0, 0.0).clamp(-6, 2), *rest


gym.register(
    id="K1-Race-Ground-v0", entry_point="k1_race_tasks:RaceEnv", disable_env_checker=True,
    kwargs={"env_cfg_entry_point": K1RaceGroundEnvCfg, "rsl_rl_cfg_entry_point": K1RaceGroundPPOCfg},
)

gym.register(
    id="K1-Race-Grass-v0", entry_point="k1_race_tasks:RaceEnv", disable_env_checker=True,
    kwargs={"env_cfg_entry_point": K1RaceGrassEnvCfg, "rsl_rl_cfg_entry_point": K1RaceGroundPPOCfg},
)


def register():
    """train.py --external_callback k1_race_tasks.register 로 부른다."""
    return sys.argv[1:]
