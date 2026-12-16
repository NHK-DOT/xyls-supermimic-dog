# Copyright (c) 2026-2027 zh
"""内容：78dog分赛道结构化动力学积分与状态更新。"""

from __future__ import annotations

import torch

from src.tasks.locomotion.sdog_supermimic.mdp.reference_rotations import mm3, mv3, quat_to_mat, so3_exp, mat_to_quat
from .state_spec import (
    ANG_BODY,
    ANG_WORLD,
    BASE_FORCE,
    BASE_POS,
    BASE_QUAT,
    CONTACT_ANY,
    FEET_POS,
    FIRST_CONTACT,
    FOOT_AIR,
    FOOT_CONTACT,
    FOOT_FORCE,
    GRAVITY,
    JOINT_POS,
    JOINT_VEL,
    LAST_AIR,
    LIN_BODY,
    LIN_WORLD,
    PHYSICAL_DIM,
    YAW,
)


def extract_delta(curr_physical: torch.Tensor, next_physical: torch.Tensor) -> torch.Tensor:
    """提取世界模型监督目标delta(52维)。"""
    d_lin_w = next_physical[:, LIN_WORLD] - curr_physical[:, LIN_WORLD]
    d_ang_b = next_physical[:, ANG_BODY] - curr_physical[:, ANG_BODY]
    d_q = next_physical[:, JOINT_POS] - curr_physical[:, JOINT_POS]
    d_dq = next_physical[:, JOINT_VEL] - curr_physical[:, JOINT_VEL]
    return torch.cat(
        (
            d_lin_w,
            d_ang_b,
            d_q,
            d_dq,
            next_physical[:, FOOT_FORCE],
            next_physical[:, BASE_FORCE],
            next_physical[:, FOOT_AIR],
            next_physical[:, FOOT_CONTACT],
            next_physical[:, CONTACT_ANY : CONTACT_ANY + 1],
        ),
        dim=-1,
    )


def integrate_physical(curr_physical: torch.Tensor, delta: torch.Tensor, dt: float, kinematics) -> torch.Tensor:
    """结合预测状态增量与精确运动学/SO(3)积分下一物理态。"""
    out = curr_physical.clone()
    d_lin_w = delta[:, 0:3]
    d_ang_b = delta[:, 3:6]
    d_q = delta[:, 6:22]
    d_dq = delta[:, 22:38]
    next_foot_force = delta[:, 38:42].clamp_min(0.0)
    next_base_force = delta[:, 42:43].clamp_min(0.0)
    next_air = delta[:, 43:47].clamp_min(0.0)
    next_contact = delta[:, 47:51].clamp_min(0.0)
    next_contact_any = (delta[:, 51:52] > 0.5).float()

    prev_lin_w = curr_physical[:, LIN_WORLD]
    next_lin_w = prev_lin_w + d_lin_w
    mid_lin_w = 0.5 * (prev_lin_w + next_lin_w)
    next_pos = curr_physical[:, BASE_POS] + mid_lin_w * dt

    r_curr = quat_to_mat(curr_physical[:, BASE_QUAT])
    next_ang_b = curr_physical[:, ANG_BODY] + d_ang_b
    mid_ang_b = 0.5 * (curr_physical[:, ANG_BODY] + next_ang_b)
    r_next = mm3(r_curr, so3_exp(mid_ang_b * dt))
    next_quat = mat_to_quat(r_next)

    rot_next, next_lin_b, ang_b_chk, next_grav, next_yaw = _kinematics_from_components(
        next_quat, next_lin_w, next_ang_b, kinematics
    )
    del ang_b_chk
    next_q = curr_physical[:, JOINT_POS] + d_q
    next_dq = curr_physical[:, JOINT_VEL] + d_dq
    next_feet = kinematics.foot_positions(next_pos, rot_next, next_q).reshape(-1, 12)

    out[:, BASE_POS] = next_pos
    out[:, BASE_QUAT] = next_quat
    out[:, LIN_WORLD] = next_lin_w
    out[:, ANG_WORLD] = mv3(rot_next, next_ang_b)
    out[:, LIN_BODY] = next_lin_b
    out[:, ANG_BODY] = next_ang_b
    out[:, GRAVITY] = next_grav
    out[:, JOINT_POS] = next_q
    out[:, JOINT_VEL] = next_dq
    out[:, FEET_POS] = next_feet
    out[:, FOOT_FORCE] = next_foot_force
    out[:, BASE_FORCE] = next_base_force
    out[:, FOOT_AIR] = next_air
    out[:, FOOT_CONTACT] = next_contact
    out[:, LAST_AIR] = torch.where(next_contact > 0.0, curr_physical[:, FOOT_AIR], curr_physical[:, LAST_AIR])
    out[:, FIRST_CONTACT] = ((curr_physical[:, FOOT_CONTACT] <= 0.0) & (next_contact > 0.0)).float()
    out[:, YAW] = next_yaw
    out[:, CONTACT_ANY : CONTACT_ANY + 1] = next_contact_any
    return out


def _kinematics_from_components(quat: torch.Tensor, lin_world: torch.Tensor, ang_body: torch.Tensor, kinematics):
    rot = quat_to_mat(quat)
    rot_t = rot.transpose(-1, -2)
    lin_body = mv3(rot_t, lin_world)
    grav = mv3(rot_t, kinematics.gravity_world.expand_as(lin_body))
    yaw = torch.atan2(rot[:, 1, 0], rot[:, 0, 0])
    return rot, lin_body, ang_body, grav, yaw
