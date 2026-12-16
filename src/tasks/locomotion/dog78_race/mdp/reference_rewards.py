# Copyright (c) 2026-2027 zh
"""内容：78dog分赛道通行、限高自适应、轮腿姿态正则、防跨骑木桥及完赛奖励。"""

from __future__ import annotations

import torch

from .state_spec import (
    ANG_BODY,
    BASE_FORCE,
    BASE_POS,
    CONTEXT_ORIGIN,
    CONTEXT_SPEED,
    CONTEXT_TRACK_ID,
    FEET_POS,
    FIRST_CONTACT,
    FOOT_CONTACT,
    FOOT_FORCE,
    GRAVITY,
    JOINT_POS,
    JOINT_VEL,
    LAST_ACTION,
    LAST_AIR,
    LIN_BODY,
    PREV_PROGRESS,
)


def compute_reward_terms(
    cfg,
    state,
    actions: torch.Tensor,
    next_state,
    failure: torch.Tensor,
    heightmap: torch.Tensor,
    track_map,
    surface,
    dt: float,
    *,
    leg_idx: torch.Tensor,
    wheel_idx: torch.Tensor,
    default_leg_pos: torch.Tensor,
    soft_leg_limits: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """计算全部逐项未缩放奖励率，供TransitionAdapter与想象推演共用。"""
    p_next = next_state.physical
    lin_b = p_next[:, LIN_BODY]
    ang_b = p_next[:, ANG_BODY]
    grav_b = p_next[:, GRAVITY]
    cmd = state.command

    # 1. 线速度与偏航角速度跟踪（宽窄双高斯确保高速段也有平滑减速梯度）
    lin_err = (cmd[:, :2] - lin_b[:, :2]).square().sum(dim=-1)
    tracking_lin_vel = 0.5 * torch.exp(-lin_err / cfg.reward.tracking_sigma) + 0.5 * torch.exp(-lin_err / 4.0)
    ang_err = (cmd[:, 2] - ang_b[:, 2]).square()
    tracking_ang_vel = torch.exp(-ang_err / cfg.reward.tracking_sigma)

    # 2. 限高与地形起伏感知门控
    support_z = surface.height(p_next[:, BASE_POS][:, :2])
    base_h = p_next[:, BASE_POS][:, 2] - support_z
    ground_hm = heightmap[:, :187]
    terrain_relief = ground_hm.amax(dim=-1) - ground_hm.amin(dim=-1)
    uneven = terrain_relief > 0.06
    clearance_local = heightmap[:, 187:].amin(dim=-1)
    under_overhang = clearance_local < cfg.termination.overhang_trigger_m

    # 3. 赛道航点推进、车道居中、平衡木四轮稳行、梅花桩稳步、跳台真腾空及姿态合规完赛奖励
    zeros = torch.zeros_like(tracking_lin_vel)
    if track_map.plane:
        progress = zeros
        overspeed = zeros
        goal_bonus = zeros
        lane_deviation = zeros
        beam_straddle = zeros
        beam_4foot_bonus = zeros
        stone_ground = zeros
        stand_stall = zeros
        gap_jump = zeros
        in_gap_jump_window = torch.zeros_like(tracking_lin_vel, dtype=torch.bool)
        is_beam = torch.zeros_like(tracking_lin_vel, dtype=torch.bool)
        is_stones = torch.zeros_like(tracking_lin_vel, dtype=torch.bool)
    else:
        forward_gate = (lin_b[:, 0].clamp_min(0.0) / 0.25).clamp(0.0, 1.0)
        tracking_lin_vel = tracking_lin_vel * forward_gate
        tracking_ang_vel = tracking_ang_vel * forward_gate

        rel_xy_next = p_next[:, BASE_POS][:, :2] - next_state.context[:, CONTEXT_ORIGIN][:, :2]
        track_ids = next_state.context[:, CONTEXT_TRACK_ID]
        prog_next, lane_dist, _, _, raw_goal, _ = track_map.track_metrics(rel_xy_next, track_ids)
        prog_prev = state.memory[:, PREV_PROGRESS]

        tid = track_ids.long().clamp(0, track_map.num_cols - 1)
        feet_z_rel = p_next[:, FEET_POS].reshape(-1, 4, 3)[..., 2] - next_state.context[:, CONTEXT_ORIGIN][:, 2:3]
        foot_touch = p_next[:, FOOT_FORCE] > 5.0

        is_beam = track_map.is_balance_beam[tid]
        on_beam_span = is_beam & (prog_next > 1.12) & (prog_next < 3.35)
        straddle_frac = (feet_z_rel < cfg.termination.beam_min_foot_z_m).float().mean(dim=-1)
        on_beam_feet = foot_touch & (feet_z_rel >= cfg.termination.beam_min_foot_z_m)
        beam_missing_frac = (4.0 - on_beam_feet.float().sum(dim=-1)).clamp_min(0.0) / 4.0
        beam_air_all4 = (foot_touch.sum(dim=-1) == 0).float()
        beam_straddle = torch.where(
            on_beam_span,
            straddle_frac + 0.35 * beam_missing_frac + 0.80 * beam_air_all4,
            zeros,
        )
        beam_4foot_bonus = torch.where(
            on_beam_span & (on_beam_feet.sum(dim=-1) >= 3),
            torch.full_like(beam_missing_frac, 2.5),
            torch.where(on_beam_span & (on_beam_feet.sum(dim=-1) == 2), torch.full_like(beam_missing_frac, 1.0), zeros),
        )

        is_stones = track_map.is_stepping_stones[tid]
        on_stones_span = is_stones & (prog_next > 1.05) & (prog_next < 3.55)
        stone_drop_frac = ((feet_z_rel < cfg.termination.stone_min_foot_z_m) & foot_touch).float().mean(dim=-1)
        stone_ground = torch.where(on_stones_span, stone_drop_frac, torch.zeros_like(stone_drop_frac))
        beam_hip_window = is_beam & (prog_next > 0.45) & (prog_next < 3.45)

        is_gap = track_map.is_gap_assembly[tid]
        in_gap_jump_window = is_gap & (prog_next > 1.95) & (prog_next < 2.95)
        in_gap_air = is_gap & (prog_next > 2.05) & (prog_next < 2.85)
        in_takeoff = is_gap & (prog_next > 1.95) & (prog_next < 2.42)
        air_frac = (p_next[:, FOOT_FORCE] < 5.0).float().mean(dim=-1)
        all_four_air = ((p_next[:, FOOT_FORCE] < 5.0).sum(dim=-1) >= 4).float()
        feet_clear_deck = ((feet_z_rel - 0.36) / 0.14).clamp(0.0, 1.0).mean(dim=-1)
        up_takeoff = (lin_b[:, 2].clamp(0.0, 0.8) / 0.6) * in_takeoff.float()
        gap_jump = (
            torch.where(in_gap_air, 0.5 * air_frac + 0.8 * all_four_air + 0.7 * feet_clear_deck * air_frac, zeros)
            + 0.4 * up_takeoff
        )

        # 推进奖励按赛道目标速度封顶，超速部分施加以平稳平滑惩罚（跳台起跳区适度放宽）
        raw_prog_vel = (prog_next - prog_prev) / max(dt, 1e-6)
        target_speed = next_state.context[:, CONTEXT_SPEED]
        prog_cap = target_speed + torch.where(in_gap_jump_window, 0.45, 0.05)
        progress = torch.minimum(raw_prog_vel, prog_cap).clamp(-0.5, 1.2)
        overspeed_thresh = target_speed + torch.where(in_gap_jump_window, 0.55, 0.12)
        overspeed = (lin_b[:, 0] - overspeed_thresh).clamp(0.0, 4.5)

        upright_ok = grav_b[:, 2] < cfg.termination.goal_min_upright_gravity_z
        height_ok = base_h >= cfg.termination.goal_min_base_height_m
        feet_ok = (p_next[:, FOOT_CONTACT] > 0.0).sum(dim=-1) >= cfg.termination.goal_min_foot_contacts
        goal_bonus = (raw_goal & upright_ok & height_ok & feet_ok & (failure < 0.5)).float()
        lane_deviation = lane_dist.square()
        stand_stall = ((0.16 - lin_b[:, 0]).clamp_min(0.0) / 0.16) * (1.0 - goal_bonus)

    # 4. 全地形强平衡姿态抑制与限高自适应高度跟踪
    lin_vel_z = torch.where(in_gap_jump_window, torch.zeros_like(lin_b[:, 2]), lin_b[:, 2].square())
    ang_vel_xy = ang_b[:, :2].square().sum(dim=-1)
    tilt_sq = grav_b[:, :2].square().sum(dim=-1)
    orientation = torch.where(is_beam | is_stones, tilt_sq * 1.5, tilt_sq)

    target_h = torch.full_like(base_h, cfg.reward.base_height_target)
    target_h = torch.where(
        under_overhang,
        torch.minimum(target_h, (clearance_local - cfg.termination.overhang_clear_margin_m).clamp_min(0.140)),
        target_h,
    )
    base_height = (base_h - target_h).square()
    base_height = torch.where(under_overhang, base_height * 80.0, base_height)

    # 5. 轮腿协同正则：限制轮毂高速溜冰、鼓励非独木桥/非限高段主动抬腿迈步
    q_leg = p_next[:, JOINT_POS][:, leg_idx]
    hip_target = default_leg_pos[None, (0, 3, 6, 9)].expand(q_leg.shape[0], 4)
    if not track_map.plane:
        beam_hip = torch.tensor([-0.15, 0.15, -0.15, 0.15], dtype=q_leg.dtype, device=q_leg.device)
        hip_target = torch.where(beam_hip_window[:, None], beam_hip[None, :], hip_target)
    hip_splay = (q_leg[:, (0, 3, 6, 9)] - hip_target).square().sum(dim=-1)

    crouch_leg_pos = torch.tensor(
        [0.0, 1.50, -3.02, 0.0, 1.50, -3.02, 0.0, -1.50, 3.02, 0.0, -1.50, 3.02],
        dtype=q_leg.dtype,
        device=q_leg.device,
    )
    leg_err = (q_leg - default_leg_pos[None, :]).square().sum(dim=-1)
    crouch_err = (q_leg - crouch_leg_pos[None, :]).square().sum(dim=-1)
    dof_pos = torch.where(
        under_overhang,
        crouch_err * 0.45,
        torch.where(uneven, leg_err * 0.25, leg_err),
    )

    low_viol = (soft_leg_limits[None, :, 0] - q_leg).clamp_min(0.0)
    high_viol = (q_leg - soft_leg_limits[None, :, 1]).clamp_min(0.0)
    joint_limit = (low_viol + high_viol).sum(dim=-1)

    dq_wheel = p_next[:, JOINT_VEL][:, wheel_idx]
    wheel_excess = (dq_wheel.abs() - 6.5).clamp(0.0, 45.0) / 15.0
    wheel_l2 = (dq_wheel.clamp(-25.0, 25.0) / 10.0).square()
    wheel_speed_base = wheel_excess.sum(dim=-1) + 0.02 * wheel_l2.sum(dim=-1)
    wheel_speed = torch.where(is_beam | is_stones, wheel_speed_base * 1.4, wheel_speed_base)

    feet_xyz = p_next[:, FEET_POS].reshape(-1, 4, 3)
    sup_feet = surface.height(feet_xyz[..., :2])
    foot_clr = (feet_xyz[..., 2] - 0.070 - sup_feet).clamp(0.0, 0.18)
    swing_mask = (p_next[:, FOOT_FORCE] < 5.0).float()
    first_air_step = (p_next[:, FIRST_CONTACT] * p_next[:, LAST_AIR].clamp(0.04, 0.35)).sum(dim=-1)
    dq_leg_gate = (p_next[:, JOINT_VEL][:, leg_idx].abs().mean(dim=-1) / 1.5).clamp(0.0, 1.0)
    forward_move = (lin_b[:, 0] > 0.12).float()
    lift_active = forward_move * (~under_overhang).float() * (~is_beam).float()
    leg_lift = lift_active * (2.5 * first_air_step + 0.8 * (swing_mask * foot_clr).sum(dim=-1) * dq_leg_gate) + forward_move * beam_4foot_bonus

    # 6. 平滑性、能量与全非足部碰撞惩罚（机身 + 髋 + 大腿 + 小腿）
    prev_action = state.memory[:, LAST_ACTION]
    action_rate = (actions - prev_action).square().sum(dim=-1)
    dq_curr = state.physical[:, JOINT_VEL]
    dq_next = p_next[:, JOINT_VEL]
    dof_acc = ((dq_next - dq_curr) / max(dt, 1e-6)).square().sum(dim=-1)
    torques = actions.square().sum(dim=-1)
    bf = p_next[:, BASE_FORCE].squeeze(-1)
    base_contact = (bf > 25.0).float() + (bf / 250.0).clamp(0.0, 2.0)

    return {
        "tracking_lin_vel": tracking_lin_vel,
        "tracking_ang_vel": tracking_ang_vel,
        "progress": progress,
        "overspeed": overspeed,
        "goal_bonus": goal_bonus,
        "lane_deviation": lane_deviation,
        "beam_straddle": beam_straddle,
        "stone_ground": stone_ground,
        "stand_stall": stand_stall,
        "base_contact": base_contact,
        "lin_vel_z": lin_vel_z,
        "ang_vel_xy": ang_vel_xy,
        "orientation": orientation,
        "base_height": base_height,
        "hip_splay": hip_splay,
        "dof_pos": dof_pos,
        "joint_limit": joint_limit,
        "wheel_speed": wheel_speed,
        "leg_lift": leg_lift,
        "gap_jump": gap_jump,
        "action_rate": action_rate,
        "torques": torques,
        "dof_acc": dof_acc,
        "termination": failure,
    }
