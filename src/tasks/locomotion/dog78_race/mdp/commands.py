# Copyright (c) 2026-2027 zh
"""内容：基于切片赛道折线航点计算78dog的机身速度与偏航角速度指令。"""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import wrap_to_pi

from .state_spec import (
    BASE_POS,
    COMMAND_OVERRIDE,
    COMMAND_TIMER,
    CONTEXT_ORIGIN,
    CONTEXT_SPEED,
    CONTEXT_TRACK_ID,
    FORWARD,
    HEADING_TARGET,
    STANDING,
    YAW,
)


def sample_flat_commands(cfg, n: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """平地热身阶段随机采样三维速度指令与计时器。"""
    bounds = torch.tensor(cfg.commands.flat_ranges, dtype=torch.float32, device=device)
    rand = torch.rand((n, 3), dtype=torch.float32, device=device)
    cmd = bounds[:, 0] + rand * (bounds[:, 1] - bounds[:, 0])
    lo, hi = cfg.commands.resampling_time
    timer = lo + (hi - lo) * torch.rand(n, dtype=torch.float32, device=device)
    return cmd, timer, cmd[:, 2]


def course_command(cfg, state, physical: torch.Tensor, track_map) -> torch.Tensor:
    """按当前所在赛道折线前瞻目标计算机身系(vx, vy, yaw_rate)指令。"""
    if track_map.plane:
        return state.command
    rel_xy = physical[:, BASE_POS][:, :2] - state.context[:, CONTEXT_ORIGIN][:, :2]
    track_ids = state.context[:, CONTEXT_TRACK_ID]
    _, _, desired_yaw, rem_dist, _, _ = track_map.track_metrics(rel_xy, track_ids)
    yaw = physical[:, YAW]
    heading_err = wrap_to_pi(desired_yaw - yaw)
    yaw_rate = (cfg.commands.heading_stiffness * heading_err).clamp(
        -cfg.commands.max_yaw_rate, cfg.commands.max_yaw_rate
    )
    speed = state.context[:, CONTEXT_SPEED]
    # 转弯时大幅主动降速（最高降65%）、接近终点温和减速，避免转弯加速与高速冲台
    yaw_ratio = (yaw_rate.abs() / max(float(cfg.commands.max_yaw_rate), 1e-4)).clamp(0.0, 1.0)
    speed = speed * (1.0 - 0.65 * yaw_ratio)
    speed = torch.where(rem_dist < 0.25, speed.clamp_max(0.35), speed)
    vx_b = speed * torch.cos(heading_err).clamp_min(0.0)
    vy_b = speed * torch.sin(heading_err) * 0.35
    return torch.stack((vx_b, vy_b, yaw_rate), dim=-1)


def advance_commands(cfg, state, physical: torch.Tensor, dt: float, track_map):
    """推进单步速度指令与计时器，支持播放/评估固定覆盖。"""
    memory = state.memory
    if track_map.plane:
        sampled, new_timer, new_heading = sample_flat_commands(cfg, physical.shape[0], physical.device)
        expired = (memory[:, COMMAND_TIMER] - dt) <= 0.0
        cmd = torch.where(expired[:, None], sampled, state.command)
        timer = torch.where(expired, new_timer, memory[:, COMMAND_TIMER] - dt)
        heading = torch.where(expired, new_heading, memory[:, HEADING_TARGET])
    else:
        cmd = course_command(cfg, state, physical, track_map)
        timer = memory[:, COMMAND_TIMER] - dt
        heading = memory[:, HEADING_TARGET]

    standing = memory[:, STANDING].bool()
    forward = memory[:, FORWARD].bool()
    cmd = torch.where(standing[:, None], torch.zeros_like(cmd), cmd)
    cmd = torch.where(memory[:, COMMAND_OVERRIDE, None].bool(), state.command, cmd)
    return cmd, timer, heading, standing, forward
