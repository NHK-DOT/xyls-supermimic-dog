# Copyright (c) 2026-2027 zh
"""内容：78dog四足轮腿机器人精确批量正运动学与机体系变换。"""

from __future__ import annotations

import torch

from src.tasks.locomotion.sdog_supermimic.mdp.reference_rotations import mm3, mv3, quat_to_mat
from .state_spec import BASE_POS, BASE_QUAT, JOINT_POS, LIN_WORLD, ANG_WORLD, YAW

# 来自dog78.xml的精确连杆偏置、安装旋转及轮面中心偏移（按FL, FR, RL, RR顺序）
_HIP_POS = (
    (0.2165, 0.0875, 1.065e-9),
    (0.2165, -0.0875, 1.065e-9),
    (-0.2230, 0.0875, 1.065e-9),
    (-0.2230, -0.0875, 1.065e-9),
)
_HIP_QUAT = (
    (0.5, -0.5, 0.5, -0.5),
    (0.5, -0.5, 0.5, -0.5),
    (0.5, -0.5, 0.5, -0.5),
    (0.5, -0.5, 0.5, -0.5),
)
_THIGH_POS = (
    (-0.0209043, 0.000785687, 0.0643529),
    (0.0209043, -0.000785687, 0.0643529),
    (-0.0209043, -0.000785687, -0.0578529),
    (0.0209043, 0.000785687, -0.0578529),
)
_S = 0.7071067811865475
_THIGH_QUAT = (
    (_S, 0.0, -_S, 0.0),
    (_S, 0.0, -_S, 0.0),
    (_S, 0.0, -_S, 0.0),
    (_S, 0.0, -_S, 0.0),
)
_CALF_POS = (
    (0.0, 0.229, 0.0963),
    (0.0, 0.229, -0.0963),
    (0.0, 0.229, 0.0963),
    (0.0, 0.229, -0.0963),
)
_WHEEL_SITE_POS = (
    (-0.0379253, 0.281038, 0.0196 + 0.057),
    (-0.0379254, 0.281038, -0.0366 - 0.040),
    (0.0379253, 0.281038, 0.0366 + 0.040),
    (0.0379253, 0.281038, -0.0196 - 0.057),
)


def _rot_z(theta: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(theta), torch.sin(theta)
    zero = torch.zeros_like(theta)
    one = torch.ones_like(theta)
    return torch.stack(
        (c, -s, zero,
         s, c, zero,
         zero, zero, one),
        dim=-1,
    ).reshape(theta.shape + (3, 3))


class Dog78Kinematics:
    """缓存静态链结构常量并批量计算78dog机身运动学及4轮心世界坐标。"""

    def __init__(self, device: str | torch.device = "cpu"):
        dev = torch.device(device)
        self.hip_pos = torch.tensor(_HIP_POS, dtype=torch.float32, device=dev)
        self.hip_rot = quat_to_mat(torch.tensor(_HIP_QUAT, dtype=torch.float32, device=dev))
        self.thigh_pos = torch.tensor(_THIGH_POS, dtype=torch.float32, device=dev)
        self.thigh_rot = quat_to_mat(torch.tensor(_THIGH_QUAT, dtype=torch.float32, device=dev))
        self.calf_pos = torch.tensor(_CALF_POS, dtype=torch.float32, device=dev)
        self.wheel_site_pos = torch.tensor(_WHEEL_SITE_POS, dtype=torch.float32, device=dev)
        self.gravity_world = torch.tensor((0.0, 0.0, -1.0), dtype=torch.float32, device=dev)

    def body_kinematics(self, physical: torch.Tensor):
        rotation = quat_to_mat(physical[:, BASE_QUAT])
        rot_t = rotation.transpose(-1, -2)
        linear_body = mv3(rot_t, physical[:, LIN_WORLD])
        angular_body = mv3(rot_t, physical[:, ANG_WORLD])
        gravity_body = mv3(rot_t, self.gravity_world.expand_as(linear_body))
        yaw = torch.atan2(rotation[:, 1, 0], rotation[:, 0, 0])
        return rotation, linear_body, angular_body, gravity_body, yaw

    def foot_positions(self, base_pos: torch.Tensor, base_rot: torch.Tensor, joint_pos: torch.Tensor) -> torch.Tensor:
        """计算4个轮面中心site在世界系下的位置，形状(B, 4, 3)。"""
        legs = joint_pos.reshape(-1, 4, 4)
        q_hip = legs[..., 0]
        q_thigh = legs[..., 1]
        q_calf = legs[..., 2]

        r_b = base_rot[:, None, :, :]
        p_hip = base_pos[:, None, :] + mv3(r_b, self.hip_pos[None, :, :])
        r_hip = mm3(mm3(r_b, self.hip_rot[None, :, :, :]), _rot_z(q_hip))

        p_thigh = p_hip + mv3(r_hip, self.thigh_pos[None, :, :])
        r_thigh = mm3(mm3(r_hip, self.thigh_rot[None, :, :, :]), _rot_z(q_thigh))

        p_calf = p_thigh + mv3(r_thigh, self.calf_pos[None, :, :])
        r_calf = mm3(r_thigh, _rot_z(q_calf))

        return p_calf + mv3(r_calf, self.wheel_site_pos[None, :, :])
