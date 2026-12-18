# Copyright (c) 2026-2027 zh
"""内容：78dog四足轮腿机器人参考资产与MjLab实体配置。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mujoco
import torch
from mjlab.actuator import BuiltinVelocityActuatorCfg, IdealPdActuator, IdealPdActuatorCfg
from mjlab.actuator.actuator import ActuatorCmd
from mjlab.actuator.pd_actuator import pd_torque
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

DOG78_XML: Path = Path(__file__).resolve().parent / "xmls" / "dog78.xml"

DOG78_JOINT_NAMES: tuple[str, ...] = (
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FL_wheel_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "FR_wheel_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "RL_wheel_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
    "RR_wheel_joint",
)

DOG78_LEG_JOINT_NAMES: tuple[str, ...] = tuple(
    name for name in DOG78_JOINT_NAMES if not name.endswith("_wheel_joint")
)

DOG78_WHEEL_JOINT_NAMES: tuple[str, ...] = tuple(
    name for name in DOG78_JOINT_NAMES if name.endswith("_wheel_joint")
)

DOG78_DEFAULT_JOINT_POS: dict[str, float] = {
    "FL_hip_joint": 0.0,
    "FL_thigh_joint": 0.94248,
    "FL_calf_joint": -2.02066,
    "FL_wheel_joint": 0.0,
    "FR_hip_joint": 0.0,
    "FR_thigh_joint": 0.94248,
    "FR_calf_joint": -2.04906,
    "FR_wheel_joint": 0.0,
    "RL_hip_joint": 0.0,
    "RL_thigh_joint": -0.94248,
    "RL_calf_joint": 2.04906,
    "RL_wheel_joint": 0.0,
    "RR_hip_joint": 0.0,
    "RR_thigh_joint": -0.94248,
    "RR_calf_joint": 2.02066,
    "RR_wheel_joint": 0.0,
}

DOG78_INIT_STATE = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.37612),
    joint_pos=DOG78_DEFAULT_JOINT_POS,
    joint_vel={".*": 0.0},
)


def _get_dog78_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(DOG78_XML))
    spec.assets = {}
    return spec


@dataclass(kw_only=True)
class AsymmetricPdActuatorCfg(IdealPdActuatorCfg):
    """非对称驱动/制动PD执行器配置：启动(同向做功)上限31.7 N·m，制动(反向耗散)上限34.4 N·m。"""

    drive_effort_limit: float = 31.7

    def build(self, entity, target_ids: list[int], target_names: list[str]) -> AsymmetricPdActuator:
        return AsymmetricPdActuator(self, entity, target_ids, target_names)


class AsymmetricPdActuator(IdealPdActuator):
    """按力矩与关节角速度符号区分驱动/制动的PD执行器。"""

    param_names = ("stiffness", "damping", "force_limit", "drive_limit")

    def __init__(self, cfg: AsymmetricPdActuatorCfg, entity, target_ids: list[int], target_names: list[str]) -> None:
        super().__init__(cfg, entity, target_ids, target_names)
        self.drive_limit: torch.Tensor | None = None

    def initialize(self, mj_model, model, data, device: str) -> None:
        super().initialize(mj_model, model, data, device)
        self.drive_limit = torch.full(
            (data.nworld, len(self._target_names)),
            float(self.cfg.drive_effort_limit),
            dtype=torch.float,
            device=device,
        )

    @staticmethod
    def control_law(params: dict[str, torch.Tensor], cmd: ActuatorCmd) -> torch.Tensor:
        torque = pd_torque(params["stiffness"], params["damping"], cmd)
        brake_limit = params["force_limit"]
        drive_limit = params["drive_limit"]
        limit = torch.where((torque * cmd.vel) < 0.0, brake_limit, drive_limit)
        return torch.clamp(torque, -limit, limit)


def get_dog78_robot_cfg(cfg=None) -> EntityCfg:
    """构建78dog 16自由度轮腿机器人EntityCfg：腿部启动上限31.7 N·m、制动上限34.4 N·m，轮毂9.0 N·m。"""
    leg_stiffness = 52.0 if cfg is None else cfg.control.leg_stiffness
    leg_damping = 2.4 if cfg is None else cfg.control.leg_damping
    brake_effort = 34.4 if cfg is None else float(cfg.control.leg_effort_limit)
    drive_effort = min(31.7 if cfg is None else float(getattr(cfg.control, "leg_drive_effort_limit", 31.7)), brake_effort)
    wheel_damping = 0.5 if cfg is None else cfg.control.wheel_damping
    wheel_effort = min(9.0 if cfg is None else float(cfg.control.wheel_effort_limit), 31.7)
    soft_limit = 0.9 if cfg is None else cfg.control.soft_joint_pos_limit_factor

    collision = CollisionCfg(
        geom_names_expr=(".*_collision",),
        contype=1,
        conaffinity=1,
        condim={"^[FR][LR]_foot_collision$": 3, ".*": 1},
        priority={"^[FR][LR]_foot_collision$": 1, ".*": 0},
        friction={"^[FR][LR]_foot_collision$": (1.0, 0.005, 0.0005)},
        solref=(0.01, 1.0),
        disable_other_geoms=True,
    )
    leg_actuator = AsymmetricPdActuatorCfg(
        target_names_expr=(".*_hip_joint", ".*_thigh_joint", ".*_calf_joint"),
        stiffness=leg_stiffness,
        damping=leg_damping,
        effort_limit=brake_effort,
        drive_effort_limit=drive_effort,
    )
    wheel_actuator = BuiltinVelocityActuatorCfg(
        target_names_expr=(".*_wheel_joint",),
        damping=wheel_damping,
        effort_limit=wheel_effort,
    )
    return EntityCfg(
        init_state=DOG78_INIT_STATE,
        collisions=(collision,),
        spec_fn=_get_dog78_spec,
        articulation=EntityArticulationInfoCfg(
            actuators=(leg_actuator, wheel_actuator),
            soft_joint_pos_limit_factor=soft_limit,
        ),
    )
