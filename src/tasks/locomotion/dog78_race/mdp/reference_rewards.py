# Copyright (c) 2026-2027 zh
"""内容：78dog分赛道通行、限高自适应、轮腿姿态正则、防跨骑木桥及完赛奖励。"""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import wrap_to_pi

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
    YAW,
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

    # 1. 紧凑速度与偏航跟踪（聚焦低高速差并配合转弯限速，消除追求飙车倾向）
    lin_err = (cmd[:, :2] - lin_b[:, :2]).square().sum(dim=-1)
    tracking_lin_vel = 0.75 * torch.exp(-lin_err / 0.08) + 0.25 * torch.exp(-lin_err / 0.50)
    ang_err = (cmd[:, 2] - ang_b[:, 2]).square()
    tracking_ang_vel = torch.exp(-ang_err / 0.15)
    turn_intensity = (cmd[:, 2].abs() / 0.40).clamp(0.0, 1.0)
    lin_acc_sq = ((lin_b - state.physical[:, LIN_BODY]) / max(dt, 1e-6)).square().sum(dim=-1).clamp_max(80.0)

    # 2. 限高与地形起伏感知门控（仅在机身前后±0.34m真实接近限高栏时触发屈身，入场前与出场后保持自然站高）
    support_z = surface.height(p_next[:, BASE_POS][:, :2])
    base_h = p_next[:, BASE_POS][:, 2] - support_z
    ground_hm = heightmap[:, :187]
    terrain_relief = ground_hm.amax(dim=-1) - ground_hm.amin(dim=-1)
    uneven = terrain_relief > 0.06
    yaw = p_next[:, YAW]
    fwd = torch.stack((torch.cos(yaw), torch.sin(yaw)), dim=-1)
    base_xy_next = p_next[:, BASE_POS][:, :2]
    offsets = (-0.35, -0.25, -0.15, -0.05, 0.05, 0.15, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65)
    clearance_local = surface.clearance(base_xy_next + offsets[0] * fwd)
    for off in offsets[1:]:
        clearance_local = torch.minimum(clearance_local, surface.clearance(base_xy_next + off * fwd))
    under_overhang = clearance_local < cfg.termination.overhang_trigger_m

    # 3. 赛道航点推进、车道居中、平衡木四轮稳行、梅花桩稳步、跳台转正一跳、高墙两步跃及平滑步态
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
        in_gap_air = torch.zeros_like(tracking_lin_vel, dtype=torch.bool)
        in_gap_jump_window = torch.zeros_like(tracking_lin_vel, dtype=torch.bool)
        in_gap_turn_window = torch.zeros_like(tracking_lin_vel, dtype=torch.bool)
        in_wall_climb_win = torch.zeros_like(tracking_lin_vel, dtype=torch.bool)
        in_stones_entry = torch.zeros_like(tracking_lin_vel, dtype=torch.bool)
        in_stones_gap_step = torch.zeros_like(tracking_lin_vel, dtype=torch.bool)
        on_stones_span = torch.zeros_like(tracking_lin_vel, dtype=torch.bool)
        in_tire_climb = torch.zeros_like(tracking_lin_vel, dtype=torch.bool)
        is_clearance = torch.zeros_like(tracking_lin_vel, dtype=torch.bool)
        is_beam_step = torch.zeros_like(tracking_lin_vel, dtype=torch.bool)
        is_beam = torch.zeros_like(tracking_lin_vel, dtype=torch.bool)
        on_beam_span = torch.zeros_like(tracking_lin_vel, dtype=torch.bool)
        beam_hip_window = torch.zeros_like(tracking_lin_vel, dtype=torch.bool)
        beam_step_up = torch.zeros_like(tracking_lin_vel, dtype=torch.bool)
        is_stones = torch.zeros_like(tracking_lin_vel, dtype=torch.bool)
        is_tire = torch.zeros_like(tracking_lin_vel, dtype=torch.bool)
        is_wall = torch.zeros_like(tracking_lin_vel, dtype=torch.bool)
        is_pit = torch.zeros_like(tracking_lin_vel, dtype=torch.bool)
        heading_err = torch.zeros_like(tracking_lin_vel)
        clr_straight_win = torch.zeros_like(tracking_lin_vel, dtype=torch.bool)
        clr_recover = torch.zeros_like(tracking_lin_vel, dtype=torch.bool)
        prog_next = zeros
        eff_support_z = support_z
        lift_track_mask = zeros
    else:
        rel_xy_next = base_xy_next - next_state.context[:, CONTEXT_ORIGIN][:, :2]
        track_ids = next_state.context[:, CONTEXT_TRACK_ID]
        prog_next, lane_dist, desired_yaw, _, raw_goal, _ = track_map.track_metrics(rel_xy_next, track_ids)
        prog_prev = state.memory[:, PREV_PROGRESS]
        heading_err = wrap_to_pi(desired_yaw - yaw)

        tid = track_ids.long().clamp(0, track_map.num_cols - 1)
        feet_xyz_rel = p_next[:, FEET_POS].reshape(-1, 4, 3) - next_state.context[:, CONTEXT_ORIGIN][:, None, :]
        feet_y_rel = feet_xyz_rel[..., 1]
        feet_z_rel = feet_xyz_rel[..., 2]
        foot_touch = p_next[:, FOOT_FORCE] > 3.0

        target_speed = next_state.context[:, CONTEXT_SPEED]
        is_stones = track_map.is_stepping_stones[tid]
        is_tire = track_map.is_tire_array[tid]
        slow_track = is_stones | is_tire
        raw_prog_vel = (prog_next - prog_prev) / max(dt, 1e-6)
        turn_align_need = (heading_err.abs() > 0.16) | (lane_dist.abs() > 0.10)
        turn_mask = track_map.is_gap_assembly[tid] & (prog_next > 1.55) & (prog_next < 2.22) & turn_align_need
        gate_den = torch.maximum(0.55 * target_speed, torch.full_like(target_speed, 0.06))
        forward_gate = torch.where(
            turn_mask,
            torch.ones_like(raw_prog_vel),
            (raw_prog_vel.clamp_min(0.0) / gate_den).clamp(0.0, 1.0),
        )
        tracking_lin_vel = tracking_lin_vel * forward_gate
        tracking_ang_vel = tracking_ang_vel * forward_gate
        turn_intensity = torch.maximum(turn_intensity, (heading_err.abs() / 0.35).clamp(0.0, 1.0))
        beam_move_gate = (raw_prog_vel / 0.15).clamp(0.0, 1.0)
        is_beam = track_map.is_balance_beam[tid]
        beam_hip_window = is_beam & (prog_next < 3.70)
        beam_step_up = is_beam & (prog_next > 0.25) & (prog_next <= 1.25)
        on_beam_span = is_beam & (prog_next > 1.20) & (prog_next < 3.35)
        beam_reward_y = min(float(cfg.termination.beam_max_foot_y_m), 0.199)
        foot_on_beam = (
            (feet_y_rel.abs() <= beam_reward_y)
            & (feet_z_rel >= cfg.termination.beam_min_foot_z_m)
            & (feet_z_rel <= cfg.termination.beam_max_foot_z_m)
        )
        lat_viol = ((feet_y_rel.abs() - 0.193).clamp(0.0, 0.10) / 0.03).mean(dim=-1)
        low_viol_z = ((cfg.termination.beam_min_foot_z_m + 0.010 - feet_z_rel).clamp(0.0, 0.10) / 0.05).mean(dim=-1)
        high_viol_z = ((feet_z_rel - (cfg.termination.beam_max_foot_z_m - 0.008)).clamp(0.0, 0.10) / 0.04).mean(dim=-1)
        beam_missing_frac = (4.0 - foot_on_beam.float().sum(dim=-1)).clamp_min(0.0) / 4.0
        beam_straddle = torch.where(
            on_beam_span,
            0.55 * (lat_viol + low_viol_z + high_viol_z) + 0.45 * beam_missing_frac,
            torch.where(is_beam & (prog_next > 0.30) & (prog_next < 3.65), 1.10 * lat_viol, zeros),
        )
        on_beam_count = foot_on_beam.sum(dim=-1)
        # 四肢越贴近独木桥中心线(y=0)，持续给予越高的平滑中心奖励（双峰连续梯度，越居中越高）
        feet_center_closeness = (
            0.55 * torch.exp(-(feet_y_rel.abs() / 0.192).square()).mean(dim=-1)
            + 0.45 * ((0.210 - feet_y_rel.abs()).clamp(0.0, 0.030) / 0.030).mean(dim=-1)
        )
        feet_center_all4 = torch.exp(-((feet_y_rel.abs() - 0.184).clamp_min(0.0) / 0.014).square()).prod(dim=-1)
        worst_foot_margin = torch.exp(-((feet_y_rel.abs().amax(dim=-1) - 0.191).clamp_min(0.0) / 0.006).square())
        beam_axis_lock = torch.exp(-(lane_dist / 0.012).square()) * torch.exp(-(heading_err / 0.045).square())
        main_beam_bonus = (
            torch.where(
                on_beam_count >= 4,
                torch.full_like(beam_missing_frac, 4.0) + 4.0 * feet_center_closeness + 3.0 * feet_center_all4 + 4.0 * worst_foot_margin + 3.0 * beam_axis_lock,
                torch.where(on_beam_count == 3, torch.full_like(beam_missing_frac, 1.5) + 1.5 * feet_center_closeness, feet_center_closeness),
            )
            * beam_move_gate
        )
        front_foot_margin = torch.exp(-((feet_y_rel[:, :2].abs().amax(dim=-1) - 0.189).clamp_min(0.0) / 0.006).square())
        center_bonus = (2.5 * beam_axis_lock + 2.0 * worst_foot_margin + 3.0 * front_foot_margin + 1.5 * feet_center_closeness) * (prog_next < 1.50).float()
        front_on_beam = (
            (feet_y_rel[:, :2].abs() <= 0.199)
            & (feet_z_rel[:, :2] >= 0.150)
            & (feet_z_rel[:, :2] <= 0.202)
        ).float().mean(dim=-1)
        rear_on_beam = (
            (feet_y_rel[:, 2:].abs() <= 0.199)
            & (feet_z_rel[:, 2:] >= 0.150)
            & (feet_z_rel[:, 2:] <= 0.202)
        ).float().mean(dim=-1)
        stepup_guide = (
            center_bonus
            + 2.5 * front_on_beam * ((prog_next > 0.30) & (prog_next <= 1.35)).float()
            + 4.0 * rear_on_beam * ((prog_next > 0.65) & (prog_next <= 1.35)).float()
        ) * beam_move_gate
        beam_4foot_bonus = torch.where(on_beam_span, main_beam_bonus, torch.where(is_beam, stepup_guide, zeros))

        in_stones_entry = is_stones & (prog_next > 0.25) & (prog_next <= 0.95)
        on_stones_span = is_stones & (prog_next > 0.95) & (prog_next < 3.60)
        feet_sup_h = surface.height(p_next[:, FEET_POS].reshape(-1, 4, 3)[..., :2])
        over_stone_gap = feet_sup_h < 0.165
        in_stones_gap_step = on_stones_span & over_stone_gap.any(dim=-1)
        stone_drop_frac = (
            ((feet_z_rel < cfg.termination.stone_min_foot_z_m) & foot_touch).float()
            + 0.45 * ((0.165 - feet_z_rel).clamp(0.0, 0.04) / 0.04) * foot_touch.float()
        ).mean(dim=-1)
        # 梅花桩保持至少2-3只脚踏稳，减少全空飞越
        low_support_stones = (2.0 - foot_touch.float().sum(dim=-1)).clamp_min(0.0)
        stone_ground = torch.where(on_stones_span, stone_drop_frac + 0.25 * low_support_stones, torch.zeros_like(stone_drop_frac))
        front_stones_up = ((feet_z_rel[:, :2] - 0.17) / 0.08).clamp(0.0, 1.0).mean(dim=-1)
        rear_stones_up = ((feet_z_rel[:, 2:] - 0.17) / 0.08).clamp(0.0, 1.0).mean(dim=-1)
        # 梅花桩落桩心奖励：探测四轮四周±5.5cm支撑面是否同在桩顶(>0.165m)，避免踩边缘晃动
        feet_xy_w = p_next[:, FEET_POS].reshape(-1, 4, 3)[..., :2]
        probe_d = 0.055
        p_ok = (feet_sup_h > 0.165).float()
        for ox, oy in ((probe_d, 0.0), (-probe_d, 0.0), (0.0, probe_d), (0.0, -probe_d)):
            off_xy = feet_xy_w + torch.tensor([ox, oy], dtype=feet_xy_w.dtype, device=feet_xy_w.device)
            p_ok = p_ok * (surface.height(off_xy) > 0.165).float()
        stone_center_frac = (p_ok * foot_touch.float()).sum(dim=-1) / 4.0
        stones_stepup = torch.where(in_stones_entry, 0.90 * front_stones_up + 0.90 * rear_stones_up, zeros) + torch.where(
            on_stones_span,
            0.65 * torch.where(over_stone_gap, ((feet_z_rel - 0.22) / 0.10).clamp(0.0, 1.0), torch.zeros_like(feet_z_rel)).sum(dim=-1)
            + 1.10 * stone_center_frac,
            zeros,
        )
        # 梅花桩与进出平台顶面统一为0.20m，避免过桩缝隙时参考支撑高度突然掉回0导致塌腰
        is_pit = track_map.is_brick_bark_pit[tid]
        # 轮胎阵中心镂空会导致support_z在0↔0.165m剧烈跳变，用四轮支撑均值(下限0.14m)平滑参考重心高
        in_tire_span = is_tire & (prog_next > 0.50) & (prog_next < 3.00)
        tire_smooth_sup = torch.maximum(feet_sup_h.mean(dim=-1), torch.full_like(support_z, 0.14)).clamp_max(0.165)
        eff_support_z = torch.where(
            is_stones & (prog_next > 0.60) & (prog_next < 4.10),
            torch.maximum(support_z, torch.full_like(support_z, 0.20)),
            torch.where(
                is_pit,
                torch.minimum(support_z, feet_sup_h.mean(dim=-1) + 0.04),
                torch.where(in_tire_span, tire_smooth_sup, support_z),
            ),
        )

        # 跳沟壑：先在黄台摆正身体对准绿台(±8°, <10cm)后再起跳；非摆正起跳零奖并施加显式惩罚，严禁碰沟壑白地面
        is_gap = track_map.is_gap_assembly[tid]
        in_gap_turn_window = is_gap & (prog_next > 1.55) & (prog_next < 2.26)
        in_gap_jump_window = is_gap & (prog_next >= 2.26) & (prog_next <= 2.82)
        in_gap_air = is_gap & (prog_next >= 2.28) & (prog_next <= 2.72)
        in_takeoff = is_gap & (prog_next >= 2.22) & (prog_next <= 2.44)
        gap_aligned = (heading_err.abs() < 0.14) & (lane_dist.abs() < 0.10)
        air_frac = (p_next[:, FOOT_FORCE] < 5.0).float().mean(dim=-1)
        all_four_air = ((p_next[:, FOOT_FORCE] < 5.0).sum(dim=-1) >= 4).float()
        feet_clear_deck = ((feet_z_rel - 0.36) / 0.14).clamp(0.0, 1.0).mean(dim=-1)
        up_takeoff = (lin_b[:, 2].clamp(0.0, 0.8) / 0.6) * in_takeoff.float()
        jumping_now = is_gap & (prog_next > 1.75) & (prog_next < 2.85) & ((air_frac > 0.20) | (up_takeoff > 0.12))
        unaligned_jump_pen = torch.where(
            jumping_now & (~gap_aligned),
            (
                2.5 * (heading_err.abs() - 0.08).clamp_min(0.0)
                + 2.0 * (lane_dist.abs() - 0.06).clamp_min(0.0)
                + 0.6 * ang_b[:, 2].abs()
            )
            * torch.maximum(air_frac, (up_takeoff > 0.12).float())
            + 0.25 * air_frac,
            zeros,
        )
        turn_move_gate = torch.where(turn_align_need, torch.ones_like(raw_prog_vel), (raw_prog_vel.clamp_min(0.0) / 0.25).clamp(0.0, 1.0))
        turn_align_bonus = torch.where(
            in_gap_turn_window,
            0.55 * torch.exp(-(heading_err / 0.12).square()) * torch.exp(-(lane_dist / 0.08).square()) * (1.0 - air_frac) * turn_move_gate,
            zeros,
        )

        # 高墙（蛙跳软引导）：取消单腿交替抬腿，奖励双前轮/双后轮同高落顶 + 四足同步起跳冲量 + 轻柔落地
        is_wall = track_map.is_high_wall[tid]
        in_wall_front = is_wall & (prog_next > 0.45) & (prog_next <= 1.12)
        in_wall_rear = is_wall & (prog_next > 1.12) & (prog_next < 1.65)
        in_wall_climb_win = in_wall_front | in_wall_rear
        wall_land_win = is_wall & (prog_next > 1.35) & (prog_next < 2.25)
        wall_front_pair_sync = torch.exp(-((feet_z_rel[:, 0] - feet_z_rel[:, 1]) / 0.045).square())
        wall_rear_pair_sync = torch.exp(-((feet_z_rel[:, 2] - feet_z_rel[:, 3]) / 0.045).square())
        wall_all4_sync = wall_front_pair_sync * wall_rear_pair_sync
        wall_up_impulse = (lin_b[:, 2].clamp(0.0, 1.0) / 0.65) * wall_all4_sync
        wall_front_top = ((feet_z_rel[:, :2].amin(dim=-1) - 0.24) / 0.08).clamp(0.0, 1.0) * wall_front_pair_sync
        wall_rear_top = ((feet_z_rel[:, 2:].amin(dim=-1) - 0.24) / 0.08).clamp(0.0, 1.0) * wall_rear_pair_sync
        wall_soft_land = torch.exp(-lin_b[:, 2].abs() / 0.25) * torch.exp(-grav_b[:, :2].square().sum(dim=-1) / 0.04)
        wall_two_step = (
            torch.where(in_wall_front, 1.30 * wall_front_top + 0.90 * wall_up_impulse, zeros)
            + torch.where(in_wall_rear, 1.30 * wall_rear_top + 0.60 * wall_up_impulse + 0.40 * wall_front_top, zeros)
            + torch.where(wall_land_win, 0.50 * wall_soft_land, zeros)
        )

        # 轮胎阵正奖励：中线居中(<4.5cm)、正对(<6°)、水平(<5.5°)、抬高底盘防骑肚卡死(z≈eff_sup+0.38m)且持续推进
        tire_h_target = getattr(cfg.reward, "tire_base_height_target", 0.38)
        tire_balance_bonus = torch.where(
            is_tire,
            1.60
            * torch.exp(-(lane_dist / 0.045).square())
            * torch.exp(-(heading_err / 0.110).square())
            * torch.exp(-(grav_b[:, :2].norm(dim=-1) / 0.100).square())
            * torch.exp(-((p_next[:, BASE_POS][:, 2] - eff_support_z - tire_h_target) / 0.055).square())
            * (1.0 - (p_next[:, BASE_FORCE].squeeze(-1) > 15.0).float())
            * (raw_prog_vel / 0.14).clamp(0.0, 1.0),
            zeros,
        )
        gap_jump = (
            gap_aligned.float() * (
                torch.where(in_gap_air, 0.55 * air_frac + 0.90 * all_four_air + 0.75 * feet_clear_deck * air_frac, zeros)
                + 0.50 * up_takeoff
            )
            - unaligned_jump_pen
            + turn_align_bonus
            + wall_two_step
            + stones_stepup
            + tire_balance_bonus
        )

        # 推进奖励严格以目标速度封顶；彻底压制全地形飙车与沟壑飞跃惯性
        prog_cap = target_speed + torch.where(in_gap_air | in_wall_climb_win, 0.45, 0.0)
        progress = torch.minimum(raw_prog_vel, prog_cap).clamp(-0.5, 1.2)
        progress = torch.where(is_gap & (raw_prog_vel > 0.0), progress * 1.6, progress)
        overspeed_thresh = target_speed + torch.where(
            in_gap_air,
            0.55,
            torch.where(in_wall_climb_win, 0.55, 0.05),
        )
        overspeed = (lin_b[:, 0] - overspeed_thresh).clamp(0.0, 4.5) + 0.8 * (raw_prog_vel - overspeed_thresh).clamp(0.0, 4.5)

        upright_ok = grav_b[:, 2] < cfg.termination.goal_min_upright_gravity_z
        height_ok = base_h >= cfg.termination.goal_min_base_height_m
        feet_ok = (p_next[:, FOOT_CONTACT] > 0.0).sum(dim=-1) >= cfg.termination.goal_min_foot_contacts
        goal_bonus = (raw_goal & upright_ok & height_ok & feet_ok & (failure < 0.5)).float()
        goal_bonus = torch.where(is_beam, goal_bonus * 1.6, goal_bonus)
        is_clearance = track_map.is_clearance_frame[tid]
        clr_straight_win = is_clearance & (prog_next > 0.35) & (prog_next < 2.05)
        clr_recover = (~under_overhang) & is_clearance & (prog_next > 1.65)
        lane_deviation = torch.where(
            is_beam,
            lane_dist.square() * 30.0 + 1.0 * lane_dist.abs(),
            torch.where(
                clr_straight_win,
                lane_dist.square() * 12.0 + heading_err.square() * 10.0 + lin_b[:, 1].square() * 4.0,
                torch.where(
                    is_wall,
                    lane_dist.square() * 14.0 + heading_err.square() * 8.0,
                    torch.where(
                        is_pit,
                        lane_dist.square() * 10.0 + heading_err.square() * 6.0,
                        torch.where(
                            is_tire,
                            lane_dist.square() * 22.0
                            + 1.0 * lane_dist.abs()
                            + ((lane_dist.abs() - 0.075).clamp_min(0.0) / 0.055).square() * 8.0
                            + heading_err.square() * 14.0
                            + lin_b[:, 1].square() * 4.0,
                            torch.where(is_gap & (prog_next > 1.55) & (prog_next < 2.95), lane_dist.square() * 4.0, lane_dist.square()),
                        ),
                    ),
                ),
            ),
        )
        min_prog_stall = torch.minimum(torch.full_like(target_speed, 0.11), 0.42 * target_speed)
        stall_ref = torch.minimum(torch.full_like(target_speed, 0.14), 0.55 * target_speed)
        wall_stall = (~raw_goal) & (~(in_gap_turn_window & turn_align_need)) & (raw_prog_vel < min_prog_stall)
        backward_pen = (-raw_prog_vel).clamp(0.0, 2.0) * 6.0 + (-lin_b[:, 0]).clamp(0.0, 2.0) * 4.0
        stand_stall = (((stall_ref - raw_prog_vel).clamp(0.0, 0.35) / stall_ref.clamp_min(0.04)) + backward_pen) * (1.0 - goal_bonus)
        stand_stall = torch.where(wall_stall, stand_stall + 2.5, stand_stall)
        # 轮胎阵防骑肚卡死：进入胎区后停滞不前额外加重惩罚，迫使抬腿跨出胎孔
        stand_stall = torch.where(is_tire & (prog_next > 0.40) & (prog_next < 3.05) & (raw_prog_vel < 0.08), stand_stall + 2.0, stand_stall)
        tracking_lin_vel = torch.where(wall_stall, zeros, tracking_lin_vel)
        tracking_ang_vel = torch.where(wall_stall, zeros, tracking_ang_vel)
        # 限高栏不设悬崖重罚：在横梁下屈身且保持正面直线通过给正奖，防止进杆前刹车或左右摇晃
        straight_clr_ok = torch.exp(-(heading_err / 0.07).square()) * torch.exp(-(lane_dist / 0.06).square())
        clearance_pass = torch.where(
            under_overhang & (base_h <= clearance_local - 0.125) & (raw_prog_vel > 0.16),
            0.9 * straight_clr_ok,
            zeros,
        )
        gap_jump = gap_jump + clearance_pass
        in_tire_climb = track_map.is_tire_array[tid]
        is_beam_step = is_beam & (prog_next < 1.35)
        lift_track_mask = (is_stones | in_tire_climb | track_map.is_brick_bark_pit[tid]).float()

    # 4. 全地形稳态姿态与相对高度跟踪（梅花桩保持约0.54m总高，限高段仅下方屈身，跳台转弯段抑制提前乱跳）
    base_h_eff = p_next[:, BASE_POS][:, 2] - eff_support_z
    lin_vel_z_base = torch.where(
        in_gap_air,
        torch.zeros_like(lin_b[:, 2]),
        torch.where(
            in_gap_turn_window,
            3.0 * lin_b[:, 2].square(),
            torch.where(is_tire | is_stones, 2.5 * lin_b[:, 2].square(), lin_b[:, 2].square()),
        ),
    )
    turn_surge_pen = turn_intensity * (
        (lin_b[:, :2].norm(dim=-1) - 0.18).clamp_min(0.0).square() * 8.0
        + (ang_b[:, 2].abs() - 0.65).clamp_min(0.0).square() * 3.0
    )
    prev_action = state.memory[:, LAST_ACTION]
    act_change_raw = (actions - prev_action).norm(dim=-1)
    act_change_intensity = ((act_change_raw - 0.25) / 0.60).clamp(0.0, 1.0)
    action_change_surge_pen = torch.where(
        in_gap_air | in_wall_climb_win,
        torch.zeros_like(lin_b[:, 0]),
        act_change_intensity * (lin_b[:, :2].norm(dim=-1) - 0.18).clamp_min(0.0).square() * 8.0,
    )
    lin_acc_scale = torch.where(in_gap_jump_window, torch.full_like(lin_acc_sq, 0.20), torch.ones_like(lin_acc_sq))
    lin_vel_z = lin_vel_z_base + 0.045 * (1.0 + 2.0 * turn_intensity) * lin_acc_scale * lin_acc_sq + turn_surge_pen + action_change_surge_pen
    yaw_acc_sq = ((ang_b[:, 2] - state.physical[:, ANG_BODY][:, 2]) / max(dt, 1e-6)).square().clamp_max(200.0)
    ang_vel_xy = (
        ang_b[:, :2].square().sum(dim=-1)
        + 0.008 * turn_intensity * yaw_acc_sq
        + torch.where(clr_straight_win, 4.0 * ang_b[:, 2].square(), torch.zeros_like(ang_b[:, 2]))
        + torch.where(is_tire, 2.5 * ang_b[:, :2].square().sum(dim=-1) + 4.0 * ang_b[:, 2].square(), torch.zeros_like(ang_b[:, 2]))
        + torch.where(is_stones, 2.5 * ang_b[:, :2].square().sum(dim=-1), torch.zeros_like(ang_b[:, 2]))
    )
    tilt_sq = grav_b[:, :2].square().sum(dim=-1)
    roll_heavy_sq = 6.0 * grav_b[:, 1].square() + 0.25 * grav_b[:, 0].square()
    if not track_map.plane:
        orientation = torch.where(
            beam_step_up,
            roll_heavy_sq,
            torch.where(is_tire | is_stones, tilt_sq * 5.0, torch.where(is_beam, tilt_sq * 2.0, tilt_sq)),
        )
    else:
        orientation = tilt_sq

    target_h = torch.where(
        beam_hip_window,
        torch.full_like(base_h_eff, getattr(cfg.reward, "beam_base_height_target", 0.525)),
        torch.where(
            is_tire & (prog_next > 0.45) & (prog_next < 3.05),
            torch.full_like(base_h_eff, getattr(cfg.reward, "tire_base_height_target", 0.38)),
            torch.full_like(base_h_eff, cfg.reward.base_height_target),
        ),
    )
    target_h = torch.where(
        under_overhang,
        torch.minimum(target_h, (clearance_local - cfg.termination.overhang_clear_margin_m).clamp_min(0.140)),
        target_h,
    )
    base_height = (base_h_eff - target_h).square()
    overhang_over = (base_h_eff - target_h).clamp_min(0.0).square()
    tire_belly_low = torch.where(
        is_tire & (prog_next > 0.50) & (prog_next < 3.00),
        (0.42 - p_next[:, BASE_POS][:, 2]).clamp_min(0.0).square() * 25.0,
        zeros,
    )
    base_height = torch.where(
        under_overhang,
        base_height * 16.0 + overhang_over * 65.0,
        torch.where(clr_recover, base_height * 6.0, torch.where(is_tire, base_height * 5.0 + tire_belly_low, base_height)),
    )

    # 5. 放开轮毂自然滚动、取消无效小碎步：仅高起伏障碍才温和鼓励清晰跨步，独木桥强制最大内收对齐
    q_leg = p_next[:, JOINT_POS][:, leg_idx]
    hip_target = default_leg_pos[None, (0, 3, 6, 9)].expand(q_leg.shape[0], 4)
    if not track_map.plane:
        beam_hip = torch.tensor([-0.180, 0.180, -0.180, 0.180], dtype=q_leg.dtype, device=q_leg.device)
        hip_target = torch.where(beam_hip_window[:, None], beam_hip[None, :], hip_target)
    hip_err = (q_leg[:, (0, 3, 6, 9)] - hip_target).square().sum(dim=-1)
    hip_splay = torch.where(is_beam, hip_err * 3.0, hip_err)

    crouch_leg_pos = torch.tensor(
        [0.0, 1.50, -3.02, 0.0, 1.50, -3.02, 0.0, -1.50, 3.02, 0.0, -1.50, 3.02],
        dtype=q_leg.dtype,
        device=q_leg.device,
    )
    beam_leg_pos = torch.tensor(
        [-0.180, 0.25, -0.58, 0.180, 0.25, -0.58, -0.180, -0.25, 0.58, 0.180, -0.25, 0.58],
        dtype=q_leg.dtype,
        device=q_leg.device,
    )
    leg_err = (q_leg - default_leg_pos[None, :]).square().sum(dim=-1)
    crouch_err = (q_leg - crouch_leg_pos[None, :]).square().sum(dim=-1)
    beam_err = (q_leg - beam_leg_pos[None, :]).square().sum(dim=-1)
    beam_tall_bonus = 0.5 * torch.exp(-beam_err / 1.5) + 0.5 * torch.exp(-beam_err / 8.0)
    if not track_map.plane:
        beam_4foot_bonus = beam_4foot_bonus + torch.where(
            on_beam_span, 0.8 * beam_tall_bonus * beam_move_gate, torch.where(beam_hip_window, 0.3 * beam_tall_bonus * beam_move_gate, zeros)
        )
    beam_dof_err = torch.where(beam_step_up, beam_err * 0.04, beam_err * 0.12)
    dof_pos = torch.where(
        under_overhang,
        crouch_err * 0.45,
        torch.where(beam_hip_window, beam_dof_err, torch.where(on_stones_span, leg_err * 0.10, torch.where(uneven, leg_err * 0.25, leg_err))),
    )

    eff_limits = soft_leg_limits[None, :, :].expand(q_leg.shape[0], -1, -1).clone()
    if not track_map.plane:
        eff_limits[beam_hip_window, 0, 0] = -0.180
        eff_limits[beam_hip_window, 6, 0] = -0.180
        eff_limits[beam_hip_window, 3, 1] = 0.180
        eff_limits[beam_hip_window, 9, 1] = 0.180
    low_viol = (eff_limits[:, :, 0] - q_leg).clamp_min(0.0)
    high_viol = (q_leg - eff_limits[:, :, 1]).clamp_min(0.0)
    joint_limit = (low_viol + high_viol).sum(dim=-1)

    dq_wheel = p_next[:, JOINT_VEL][:, wheel_idx]
    # 轮胎阵软锁轮：抑制轮毂自转，引导策略以点足高抬脚一步步跨越胎区（限幅防梯度爆炸）
    wheel_speed = torch.where(
        is_tire,
        dq_wheel.square().clamp_max(64.0).mean(dim=-1) / 16.0,
        zeros,
    )

    feet_xyz = p_next[:, FEET_POS].reshape(-1, 4, 3)
    sup_feet = surface.height(feet_xyz[..., :2])
    foot_clr = (feet_xyz[..., 2] - 0.070 - sup_feet).clamp(0.0, 0.20)
    swing_mask = (p_next[:, FOOT_FORCE] < 5.0).float()
    move_thresh = torch.minimum(
        torch.full_like(lin_b[:, 0], 0.10),
        0.40 * next_state.context[:, CONTEXT_SPEED].clamp_min(0.10),
    )
    forward_move = (lin_b[:, 0] > move_thresh).float()
    lift_active = forward_move * (~under_overhang).float() * (~on_beam_span).float() * lift_track_mask * (terrain_relief > 0.04).float()
    # 仅在轮胎阵与梅花桩显著提高高抬脚奖励（HighWall改蛙跳不奖励单腿抬腿，独木桥/限高框不抬脚）
    tire_lift_mult = torch.where(in_tire_climb, 1.65, torch.where(on_stones_span, 1.45, 0.25))
    leg_lift = lift_active * tire_lift_mult * (swing_mask * (foot_clr - 0.030).clamp(0.0, 0.18)).sum(dim=-1) + forward_move * beam_4foot_bonus

    # 6. 平滑性、能量与双通道持续外力磕碰惩罚（转弯段腿部动作变化率与加速度加倍平滑，抑制过弯单腿抖动）
    act_diff = actions - prev_action
    leg_act_rate = act_diff[:, :12].square().sum(dim=-1)
    whl_act_rate = act_diff[:, 12:].square().sum(dim=-1)
    action_rate_raw = leg_act_rate + whl_act_rate
    climb_relax = (in_wall_climb_win | in_gap_jump_window | in_stones_gap_step) & (turn_intensity < 0.25)
    turn_smooth_mult = 1.0 + 1.5 * turn_intensity
    action_rate = torch.where(climb_relax, action_rate_raw * 0.60, turn_smooth_mult * leg_act_rate + whl_act_rate)
    dq_curr = state.physical[:, JOINT_VEL]
    dq_next = p_next[:, JOINT_VEL]
    leg_acc_sq = ((dq_next[:, leg_idx] - dq_curr[:, leg_idx]) / max(dt, 1e-6)).square().sum(dim=-1)
    whl_acc_sq = ((dq_next[:, wheel_idx] - dq_curr[:, wheel_idx]) / max(dt, 1e-6)).square().sum(dim=-1)
    dof_acc = turn_smooth_mult * leg_acc_sq + whl_acc_sq
    torques = actions.square().sum(dim=-1)
    bf_curr = state.physical[:, BASE_FORCE].squeeze(-1)
    bf_next = p_next[:, BASE_FORCE].squeeze(-1)
    body_hit = (bf_next > 20.0).float()
    body_sustained = ((bf_curr > 20.0) & (bf_next > 20.0)).float()
    body_contact_pen = body_hit + 2.0 * body_sustained + (bf_next / 200.0).clamp(0.0, 2.5)
    # 轮胎阵强化非足部（机身/髋/大小腿）触碰惩罚，兼顾真实384-DoF弹性胎翻沿余量
    tire_body_hit = (bf_next > 15.0).float()
    tire_body_sustained = ((bf_curr > 15.0) & (bf_next > 15.0)).float()
    tire_body_pen = 1.8 * tire_body_hit + 2.8 * tire_body_sustained + 1.5 * (bf_next / 150.0).clamp(0.0, 2.5)
    body_contact_pen = torch.where(is_tire, tire_body_pen, body_contact_pen)
    # 足部/轮子：32.76kg 整机正常站立单轮 ~80N，仅惩罚冲击骤变(>100N/step)及过载持续硬撞(>180N)
    f_curr = state.physical[:, FOOT_FORCE]
    f_next = p_next[:, FOOT_FORCE]
    foot_spike = (((f_next - f_curr).abs() - 100.0) / 100.0).clamp(0.0, 3.0)
    foot_overload = ((f_next - 180.0) / 100.0).clamp(0.0, 3.0)
    foot_sustained = ((f_curr > 180.0) & (f_next > 180.0)).float() * foot_overload
    foot_bump_scale = torch.where(
        in_wall_climb_win,
        torch.full_like(bf_next, 0.85),
        torch.where(
            is_pit,
            torch.full_like(bf_next, 0.65),
            torch.where(
                on_stones_span,
                torch.full_like(bf_next, 0.85),
                torch.where(is_tire, torch.full_like(bf_next, 1.35), torch.ones_like(bf_next)),
            ),
        ),
    )
    foot_bump_pen = foot_bump_scale * (0.25 * foot_spike.sum(dim=-1) + 0.35 * (foot_overload + 0.8 * foot_sustained).sum(dim=-1))
    base_contact = body_contact_pen + foot_bump_pen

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
