# Copyright (c) 2026-2027 zh
"""
内容：
    定义78dog在27rc-dog-race切片赛道上的控制、观测、课程、奖励与SuperMimic算法配置。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import os

from agents.supermimic.config import SuperMimicConfig
from src.assets.robots.dog78 import DOG78_DEFAULT_JOINT_POS, DOG78_INIT_STATE, DOG78_JOINT_NAMES
from src.assets.terrains.rc2027 import TILE_SIZE, TRACK_NAMES


@dataclass
class Dog78EnvCfg:
    """环境并行规模与回合时序预算。"""

    num_envs: int = 2048
    episode_length_s: float = 20.0
    num_observations: int = 53
    num_obs_history: int = 6
    num_privileged_obs: int = 89
    num_actions: int = 16
    seed: int = 1


@dataclass
class Dog78SimCfg:
    """MuJoCo/Warp物理仿真参数。"""

    timestep: float = 0.005
    iterations: int = 10
    ls_iterations: int = 20
    ccd_iterations: int = 50
    solver: str = "cg"
    broadphase: str = "nxn"
    njmax: int = 450
    nconmax: int | None = None


@dataclass
class Dog78ControlCfg:
    """78dog 12条腿位控与4个轮毂速度控制参数。"""

    decimation: int = 4
    leg_action_scale: float = 0.25
    wheel_action_scale: float = 5.0
    leg_stiffness: float = 52.0
    leg_damping: float = 2.4
    leg_drive_effort_limit: float = 31.7
    leg_effort_limit: float = 34.4
    wheel_damping: float = 0.5
    wheel_effort_limit: float = 9.0
    soft_joint_pos_limit_factor: float = 0.98
    wheel_vel_governor_enabled: bool = False
    stones_wheel_governor_enabled: bool = True
    pit_wheel_governor_enabled: bool = False
    max_body_speed_m_s: float = 0.48
    beam_max_body_speed_m_s: float = 0.42
    stones_max_body_speed_m_s: float = 0.32
    tire_max_body_speed_m_s: float = 0.32
    pit_max_body_speed_m_s: float = 0.35
    gap_jump_max_body_speed_m_s: float = 1.05
    high_wall_climb_max_body_speed_m_s: float = 1.80
    high_wall_flat_max_body_speed_m_s: float = 0.58
    beam_stepup_max_body_speed_m_s: float = 0.60
    climb_torque_gain: float = 31.7
    overspeed_brake_gain: float = 18.0


@dataclass
class Dog78InitStateCfg:
    """78dog名义站立初态与关节默认值。"""

    pos: tuple[float, float, float] = DOG78_INIT_STATE.pos
    default_joint: dict[str, float] = field(default_factory=lambda: dict(DOG78_DEFAULT_JOINT_POS))
    joint_names: tuple[str, ...] = DOG78_JOINT_NAMES


@dataclass
class Dog78CommandsCfg:
    """赛道航点导引速度与平地采样参数。"""

    resampling_time: tuple[float, float] = (3.0, 5.0)
    speed_range: tuple[float, float] = (0.34, 0.46)
    play_speed: float = 0.40
    lookahead_m: float = 0.75
    heading_stiffness: float = 1.1
    max_yaw_rate: float = 0.75
    flat_ranges: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
        (-0.40, 0.50),
        (-0.28, 0.28),
        (-0.65, 0.65),
    )
    track_speed_ranges: dict[str, tuple[float, float]] = field(
        default_factory=lambda: {
            "balance_beam": (0.34, 0.44),
            "stepping_stones": (0.19, 0.25),
            "gap_assembly": (0.34, 0.44),
            "clearance_frame": (0.34, 0.44),
            "tire_array": (0.24, 0.32),
            "brick_bark_pit": (0.28, 0.36),
            "high_wall": (0.45, 0.58),
        }
    )
    track_play_speeds: dict[str, float] = field(
        default_factory=lambda: {
            "balance_beam": 0.39,
            "stepping_stones": 0.22,
            "gap_assembly": 0.39,
            "clearance_frame": 0.39,
            "tire_array": 0.28,
            "brick_bark_pit": 0.32,
            "high_wall": 0.52,
        }
    )


@dataclass
class Dog78TerrainCfg:
    """27rc-dog-race切片赛道布局与双层高度扫描设置。"""

    track_name: str = "all"
    curriculum: bool = False
    tile_size: tuple[float, float] = TILE_SIZE
    border_width: float = 2.0
    scan_size_m: tuple[float, float] = (1.6, 1.0)
    scan_resolution_m: float = 0.10
    scan_forward_offset_m: float = 0.35
    scan_height_offset_m: float = 0.34
    field_resolution_m: float = 0.02
    field_half_margin_m: float = 2.0
    field_cache_dir: str = "logs/terrain_cache/dog78_race"
    heightmap_size: tuple[int, int] = (17, 11)


@dataclass
class Dog78DomainRandCfg:
    """物理与感知域随机化范围（WorldModel 友好的宽泛摩擦 0.25–1.80、1.5× 质心/编码器偏置、高度图抗噪、软胎刚度）。"""

    friction_range: tuple[float, float] = (0.25, 1.80)
    com_displacement_x: tuple[float, float] = (-0.06, 0.06)
    com_displacement_y: tuple[float, float] = (-0.045, 0.045)
    com_displacement_z: tuple[float, float] = (-0.045, 0.045)
    encoder_bias_range: float = 0.045
    # 注意：SuperMimic 通过可微世界模型反传 Actor 梯度，离散突变速度推扰会破坏马尔可夫转移并引爆 wm_loss；
    # 因此训练期默认关闭推扰，推扰仅用于离线 DR 压力盲测 (tools/eval_dog78_dr_stress.py)。
    push_interval_s: float = 0.0
    max_push_vel_xy: float = 0.0
    paired_terrain_friction: bool = True
    hm_noise_std: float = 0.016
    hm_bias_range: float = 0.018
    hm_dropout_prob: float = 0.05
    tire_solref_range: tuple[float, float] = (0.025, 0.040)


@dataclass
class Dog78TerminationCfg:
    """赛道完成、越线、倾覆及塌身防作弊判定阈值。"""

    max_tilt_gravity_z: float = -0.78
    climb_jump_max_tilt_gravity_z: float = -0.60
    min_base_height_m: float = 0.19
    overhang_min_base_height_m: float = 0.122
    max_base_contact_force_n: float = 1500.0
    overhang_clear_margin_m: float = 0.145
    overhang_trigger_m: float = 0.45
    goal_min_upright_gravity_z: float = -0.90
    goal_min_base_height_m: float = 0.17
    goal_min_foot_contacts: int = 2
    beam_strict_death: bool = True
    beam_min_foot_z_m: float = 0.148
    beam_max_foot_z_m: float = 0.198
    beam_max_foot_y_m: float = 0.200
    stone_min_foot_z_m: float = 0.145


@dataclass
class Dog78RewardCfg:
    """SuperMimic赛道通行与轮腿协同自适应正则奖励权重。"""

    base_height_target: float = 0.34
    beam_base_height_target: float = 0.525
    tracking_sigma: float = 0.25
    scales: dict[str, float] = field(
        default_factory=lambda: {
            "tracking_lin_vel": 5.0,
            "tracking_ang_vel": 1.6,
            "progress": 2.8,
            "overspeed": -12.0,
            "goal_bonus": 30.0,
            "lane_deviation": -3.5,
            "beam_straddle": -14.0,
            "stone_ground": -22.0,
            "stand_stall": -2.5,
            "base_contact": -8.0,
            "lin_vel_z": -1.8,
            "ang_vel_xy": -0.60,
            "orientation": -5.5,
            "base_height": -3.5,
            "hip_splay": -4.0,
            "dof_pos": -1.2,
            "joint_limit": -4.0,
            "wheel_speed": -0.80,
            "leg_lift": 0.12,
            "gap_jump": 6.0,
            "action_rate": -0.22,
            "torques": -1.5e-3,
            "dof_acc": -1.2e-5,
            "termination": -50.0,
        }
    )


@dataclass
class Dog78NoiseCfg:
    """本体观测噪声设置。"""

    add_noise: bool = True
    noise_level: float = 1.0
    ang_vel: float = 0.2
    gravity: float = 0.05
    dof_pos: float = 0.01
    dof_vel: float = 1.5
    wheel_vel: float = 1.0


@dataclass
class Dog78ScalesCfg:
    """观测缩放比例。"""

    lin_vel: float = 2.0
    ang_vel: float = 0.25
    dof_pos: float = 1.0
    dof_vel: float = 0.05
    height_measurements: float = 5.0


@dataclass
class Dog78TeacherCfg:
    """感知dropout配置。"""

    exteroceptive_dropout: float = 0.05


@dataclass
class Dog78DriverCfg:
    """外部引导策略参数（默认纯自主探索）。"""

    frac: float = 0.0
    expert_frac: float = 0.0
    fade_iterations: tuple[int, int] = (0, 0)
    policy: str = ""
    expert_policy: str = ""


@dataclass
class Dog78RunnerCfg:
    """SuperMimic训练循环参数。"""

    experiment_name: str = "dog78_race"
    max_iterations: int = 2500
    save_interval: int = 500
    eval_interval: int = 500
    log_interval: int = 1
    metric_interval: int = 10
    timing_interval: int = 1
    detailed_timing: bool = False
    enable_control_updates: bool = True
    cuda_graph: bool = True
    wm_compile: bool = True
    actor_bf16: bool = True
    critic_bf16: bool = True
    wm_bf16: bool = True
    fused_adam: bool = True
    imag_microbatch: int = 4096
    critic_microbatch: int = 32768
    replay_history_storage: str = "frames"
    standing_zero_noise: bool = True
    driver: Dog78DriverCfg = field(default_factory=Dog78DriverCfg)


@dataclass
class Dog78ViewerCfg:
    """播放相机参数。"""

    distance: float = 2.1
    elevation: float = -20.0
    azimuth: float = 65.0


@dataclass
class Dog78RaceCfg:
    """78dog在27rc-dog-race切片赛道上的完整任务配置。"""

    env: Dog78EnvCfg = field(default_factory=Dog78EnvCfg)
    sim: Dog78SimCfg = field(default_factory=Dog78SimCfg)
    control: Dog78ControlCfg = field(default_factory=Dog78ControlCfg)
    init_state: Dog78InitStateCfg = field(default_factory=Dog78InitStateCfg)
    commands: Dog78CommandsCfg = field(default_factory=Dog78CommandsCfg)
    terrain: Dog78TerrainCfg = field(default_factory=Dog78TerrainCfg)
    domain_rand: Dog78DomainRandCfg = field(default_factory=Dog78DomainRandCfg)
    termination: Dog78TerminationCfg = field(default_factory=Dog78TerminationCfg)
    reward: Dog78RewardCfg = field(default_factory=Dog78RewardCfg)
    noise: Dog78NoiseCfg = field(default_factory=Dog78NoiseCfg)
    scales: Dog78ScalesCfg = field(default_factory=Dog78ScalesCfg)
    teacher: Dog78TeacherCfg = field(default_factory=Dog78TeacherCfg)
    runner: Dog78RunnerCfg = field(default_factory=Dog78RunnerCfg)
    viewer: Dog78ViewerCfg = field(default_factory=Dog78ViewerCfg)
    algo: SuperMimicConfig = field(
        default_factory=lambda: SuperMimicConfig(
            replay_capacity=1000,
            collect_steps=4.0,
            warmup_iterations=0,
            wm_rewarmup_iterations=100,
            critic_warmup_iterations=60,
            actor_ramp_iterations=200,
            horizon=24,
            wm_window=8,
            wm_batch=2048,
            wm_updates=5,
            imag_batch=2048,
            learning_rate=1.5e-4,
            actor_lr_scale=1.5,
            lr_decay_iterations=1500,
            archive_size=50000,
            driver_frac=0.0,
            expert_frac=0.0,
            driver_fade=(0, 0),
        )
    )

    def to_dict(self) -> dict:
        return asdict(self)


def make_dog78_race_cfg(
    track_name: str = "all",
    *,
    num_envs: int | None = None,
    max_iterations: int | None = None,
) -> Dog78RaceCfg:
    """按指定赛道构造78dog SuperMimic训练配置。"""
    valid = ("all", "flat", *TRACK_NAMES)
    if track_name not in valid:
        raise ValueError(f"Unsupported track_name '{track_name}', expected one of {valid}")
    cfg = Dog78RaceCfg()
    cfg.terrain.track_name = track_name
    if track_name == "flat":
        cfg.env.episode_length_s = 12.0
    elif track_name == "stepping_stones":
        cfg.env.episode_length_s = 28.0
    elif track_name == "tire_array":
        cfg.env.episode_length_s = 28.0
    elif track_name == "brick_bark_pit":
        cfg.env.episode_length_s = 32.0
    elif track_name == "gap_assembly":
        cfg.env.episode_length_s = 26.0
    if track_name == "balance_beam":
        if os.environ.get("DOG78_BEAM_SOFT_CURRICULUM") == "1":
            cfg.termination.beam_strict_death = False
        if (env_beam_y := os.environ.get("DOG78_BEAM_MAX_FOOT_Y")):
            cfg.termination.beam_max_foot_y_m = float(env_beam_y)
    if num_envs is not None:
        cfg.env.num_envs = num_envs
    if max_iterations is not None:
        cfg.runner.max_iterations = max_iterations
    return cfg
