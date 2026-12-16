# Copyright (c) 2026-2027 zh
"""内容：生成dog78_race离线部署与导出元信息。"""

from __future__ import annotations

from src.assets.robots.dog78 import DOG78_DEFAULT_JOINT_POS, DOG78_JOINT_NAMES, DOG78_LEG_JOINT_NAMES, DOG78_WHEEL_JOINT_NAMES


def deployment_metadata(cfg, *, algorithm) -> dict:
    """从Dog78RaceCfg与SuperMimicConfig生成部署元信息字典。"""
    control = cfg.control
    action_names = list(DOG78_LEG_JOINT_NAMES) + list(DOG78_WHEEL_JOINT_NAMES)
    action_scales = [control.leg_action_scale] * 12 + [control.wheel_action_scale] * 4
    return {
        "algorithm": "supermimic_proof_teacher",
        "robot": "dog78",
        "track_name": cfg.terrain.track_name,
        "inference_action": "deterministic_mean",
        "observation_dim": 53,
        "history_length": cfg.env.num_obs_history,
        "observation_layout": [
            {"name": "velocity_command_body_xy_body_yaw", "width": 3},
            {"name": "base_angular_velocity_body", "width": 3},
            {"name": "projected_gravity_body", "width": 3},
            {"name": "leg_joint_position_offset", "width": 12},
            {"name": "joint_velocity_leg_then_wheel", "width": 16},
            {"name": "previous_unscaled_action", "width": 16},
        ],
        "joint_names": list(DOG78_JOINT_NAMES),
        "action_joint_names": action_names,
        "default_joint_positions": [float(DOG78_DEFAULT_JOINT_POS[n]) for n in DOG78_JOINT_NAMES],
        "action_scales": action_scales,
        "control_dt_seconds": float(cfg.sim.timestep * cfg.control.decimation),
        "heightmap": {
            "channels": ["support_height_offset_m", "overhead_clearance_m"],
            "shape": [2, 11, 17],
            "size_m": list(cfg.terrain.scan_size_m),
            "resolution_m": cfg.terrain.scan_resolution_m,
            "forward_offset_m": cfg.terrain.scan_forward_offset_m,
            "height_offset_m": cfg.terrain.scan_height_offset_m,
        },
        "actor_input_dim": algorithm.prop_latent_dim + 53 + algorithm.height_latent_dim,
    }
