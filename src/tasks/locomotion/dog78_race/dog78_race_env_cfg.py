# Copyright (c) 2026-2027 zh
"""内容：装配78dog分赛道ManagerBasedRlEnvCfg，复用MjLab物理仿真与接触传感。"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg, mdp as envs_mdp
from mjlab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg
from mjlab.managers import EventTermCfg, SceneEntityCfg, TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg, TerrainGeneratorCfg
from mjlab.viewer import ViewerConfig

from src.assets.robots.dog78 import (
    DOG78_LEG_JOINT_NAMES,
    DOG78_WHEEL_JOINT_NAMES,
    get_dog78_robot_cfg,
)
from src.assets.terrains.rc2027 import Rc2027SubTerrainCfg, TRACK_NAMES
from src.config.dog78 import Dog78RaceCfg


def _terrain_cfg(cfg: Dog78RaceCfg) -> TerrainEntityCfg:
    if cfg.terrain.track_name == "flat":
        return TerrainEntityCfg(terrain_type="plane", num_envs=cfg.env.num_envs)
    names = TRACK_NAMES if cfg.terrain.track_name == "all" else (cfg.terrain.track_name,)
    sub_terrains = {
        name: Rc2027SubTerrainCfg(track_name=name, size=cfg.terrain.tile_size)
        for name in names
    }
    return TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=TerrainGeneratorCfg(
            size=cfg.terrain.tile_size,
            num_rows=1,
            num_cols=len(names),
            border_width=cfg.terrain.border_width,
            color_scheme="height",
            curriculum=True,
            sub_terrains=sub_terrains,
        ),
        num_envs=cfg.env.num_envs,
    )


def make_dog78_race_env_cfg(cfg: Dog78RaceCfg) -> ManagerBasedRlEnvCfg:
    """构造dog78_race原物件切片赛道底层仿真配置。"""
    foot_geoms = ("FL_foot_collision", "FR_foot_collision", "RL_foot_collision", "RR_foot_collision")
    feet_sensor = ContactSensorCfg(
        name="feet_ground_contact",
        primary=ContactMatch(mode="geom", pattern=foot_geoms, entity="robot"),
        secondary=ContactMatch(mode="body", pattern="terrain"),
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        track_air_time=True,
        history_length=3,
    )
    base_sensor = ContactSensorCfg(
        name="base_ground_contact",
        primary=ContactMatch(mode="body", pattern=("base", ".*_hip", ".*_thigh", ".*_calf"), entity="robot"),
        secondary=None,
        fields=("found", "force"),
        reduce="netforce",
        num_slots=1,
        history_length=3,
    )

    is_flat = cfg.terrain.track_name == "flat"
    pose_range = (
        {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (0.005, 0.02), "yaw": (-3.14, 3.14)}
        if is_flat
        else {"x": (-0.08, 0.08), "y": (-0.06, 0.06), "z": (0.005, 0.02), "yaw": (-0.12, 0.12)}
    )
    domain = cfg.domain_rand
    eb = float(domain.encoder_bias_range)

    events = {
        "reset_root": EventTermCfg(
            func=envs_mdp.reset_root_state_uniform,
            mode="reset",
            params={"pose_range": pose_range, "velocity_range": {}},
        ),
        "reset_joints": EventTermCfg(
            func=envs_mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
                "position_range": (0.0, 0.0),
                "velocity_range": (0.0, 0.0),
            },
        ),
        "foot_friction_slide": EventTermCfg(
            func=envs_mdp.dr.geom_friction,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=foot_geoms),
                "operation": "abs",
                "distribution": "uniform",
                "ranges": tuple(domain.friction_range),
                "axes": [0],
                "shared_random": True,
            },
        ),
        "encoder_bias": EventTermCfg(
            func=envs_mdp.dr.encoder_bias,
            mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot"), "bias_range": (-eb, eb)},
        ),
        "base_com": EventTermCfg(
            func=envs_mdp.dr.body_com_offset,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names=("base",)),
                "operation": "add",
                "ranges": {
                    0: tuple(domain.com_displacement_x),
                    1: tuple(domain.com_displacement_y),
                    2: tuple(domain.com_displacement_z),
                },
            },
        ),
    }

    actions = {
        "leg_pos": JointPositionActionCfg(
            entity_name="robot",
            actuator_names=DOG78_LEG_JOINT_NAMES,
            scale=cfg.control.leg_action_scale,
            use_default_offset=True,
            preserve_order=True,
        ),
        "wheel_vel": JointVelocityActionCfg(
            entity_name="robot",
            actuator_names=DOG78_WHEEL_JOINT_NAMES,
            scale=cfg.control.wheel_action_scale,
            use_default_offset=False,
            preserve_order=True,
        ),
    }

    mujoco_cfg = MujocoCfg(
        timestep=cfg.sim.timestep,
        iterations=cfg.sim.iterations,
        ls_iterations=cfg.sim.ls_iterations,
        ccd_iterations=cfg.sim.ccd_iterations,
        solver=cfg.sim.solver,
    )

    sim_cfg = SimulationCfg(
        mujoco=mujoco_cfg,
        njmax=cfg.sim.njmax,
        nconmax=cfg.sim.nconmax,
        broadphase=cfg.sim.broadphase,
    )

    return ManagerBasedRlEnvCfg(
        scene=SceneCfg(
            num_envs=cfg.env.num_envs,
            env_spacing=1.0,
            terrain=_terrain_cfg(cfg),
            entities={"robot": get_dog78_robot_cfg(cfg)},
            sensors=(feet_sensor, base_sensor),
        ),
        observations={},
        actions=actions,
        events=events,
        terminations={"time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True)},
        decimation=cfg.control.decimation,
        episode_length_s=cfg.env.episode_length_s,
        sim=sim_cfg,
        viewer=ViewerConfig(
            origin_type=ViewerConfig.OriginType.ASSET_ROOT,
            entity_name="robot",
            distance=cfg.viewer.distance,
            elevation=cfg.viewer.elevation,
            azimuth=cfg.viewer.azimuth,
            lookat=(0.0, 0.0, 0.15),
        ),
    )
