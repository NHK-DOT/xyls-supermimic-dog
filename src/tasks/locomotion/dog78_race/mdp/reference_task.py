# Copyright (c) 2026-2027 zh
"""
内容：
    78dog分赛道SuperMimic核心任务模型（观测、双层高度图、世界模型接口、奖励与完成/终止判定）。
"""

from __future__ import annotations

import torch
from mjlab.utils.lab_api.math import quat_apply_inverse

from agents.supermimic.interfaces import TaskState

from .commands import advance_commands, sample_flat_commands
from .reference_kinematics import Dog78Kinematics
from .reference_rewards import compute_reward_terms
from .state_spec import (
    ANG_BODY,
    ANG_WORLD,
    BASE_FORCE,
    BASE_POS,
    BASE_QUAT,
    COMMAND_OVERRIDE,
    COMMAND_TIMER,
    CONTACT_ANY,
    CONTEXT_ENCODER_BIAS,
    CONTEXT_EXTEROCEPTIVE_MASK,
    CONTEXT_ORIGIN,
    CONTEXT_PHYSICS,
    CONTEXT_SPEED,
    CONTEXT_TRACK_ID,
    FEET_POS,
    FIRST_CONTACT,
    FOOT_AIR,
    FOOT_CONTACT,
    FOOT_FORCE,
    FORWARD,
    GRAVITY,
    HEADING_TARGET,
    HEIGHTMAP_SINGLE_DIM,
    JOINT_POS,
    JOINT_VEL,
    LAST_ACTION,
    LAST_AIR,
    LEG_JOINT_INDICES,
    LIN_BODY,
    LIN_WORLD,
    MODEL_INPUT_DIM,
    PHYSICAL_DIM,
    PREV_PROGRESS,
    PROPRIO_TERM_DIMS,
    SPEC,
    STANDING,
    WHEEL_JOINT_INDICES,
    YAW,
)
from .structured_dynamics import extract_delta, integrate_physical
from .terrains import PlaneSurface


class Dog78RaceTaskModel:
    """实现SuperMimic全部张量任务契约，供真实环境与世界模型想象推演共用。"""

    observation_term_dims: tuple[int, ...] = PROPRIO_TERM_DIMS

    def __init__(
        self,
        cfg,
        default_joint_pos: torch.Tensor,
        soft_joint_limits: torch.Tensor,
        surface,
        track_map,
        *,
        device: str | torch.device = "cpu",
    ):
        self.cfg = cfg
        self.spec = SPEC
        self.model_input_dim = MODEL_INPUT_DIM
        self.device = torch.device(device)
        self.dt = float(cfg.sim.timestep * cfg.control.decimation)
        self.surface = surface
        self.track_map = track_map
        self.kinematics = Dog78Kinematics(self.device)
        self.default_joint_pos = default_joint_pos.to(self.device)
        self.leg_idx = torch.tensor(LEG_JOINT_INDICES, dtype=torch.long, device=self.device)
        self.wheel_idx = torch.tensor(WHEEL_JOINT_INDICES, dtype=torch.long, device=self.device)
        self.default_leg_pos = self.default_joint_pos[self.leg_idx]
        self.soft_joint_limits = soft_joint_limits.to(self.device)
        self.soft_leg_limits = self.soft_joint_limits[self.leg_idx]
        self.reward_scales = dict(cfg.reward.scales)

        # 供Prioritized Replay提取事件评分：gravity_xy(19,20), lin_body(13,14,15), base_force(70)
        self.replay_feature_indices = torch.tensor(
            (19, 20, 13, 14, 15, 70), dtype=torch.long, device=self.device
        )

        # 构造body-aligned 17 x 11 高度扫描局部网格
        sx, sy = cfg.terrain.scan_size_m
        nx, ny = cfg.terrain.heightmap_size
        xs = torch.linspace(-0.5 * sx, 0.5 * sx, nx, device=self.device) + cfg.terrain.scan_forward_offset_m
        ys = torch.linspace(-0.5 * sy, 0.5 * sy, ny, device=self.device)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        self.scan_local_xy = torch.stack((gx.reshape(-1), gy.reshape(-1)), dim=-1)  # (187, 2)

        # 观测噪声标准差向量 (53,)
        n = cfg.noise
        lvl = float(n.noise_level) if n.add_noise else 0.0
        self.obs_noise_std = torch.cat((
            torch.zeros(3, device=self.device),
            torch.full((3,), n.ang_vel * cfg.scales.ang_vel * lvl, device=self.device),
            torch.full((3,), n.gravity * lvl, device=self.device),
            torch.full((12,), n.dof_pos * cfg.scales.dof_pos * lvl, device=self.device),
            torch.full((12,), n.dof_vel * cfg.scales.dof_vel * lvl, device=self.device),
            torch.full((4,), n.wheel_vel * cfg.scales.dof_vel * lvl, device=self.device),
            torch.zeros(16, device=self.device),
        ))
        self.raw_env = None
        self._wheel_geom_ids = None
        self._foot_site_ids = None
        self.apply_hm_dr = False
        self._hm_bias_env: torch.Tensor | None = None

    def configure_collection_compile(self, *, enabled: bool, backend: str) -> None:
        del enabled, backend

    def bind_env(self, raw_env) -> None:
        self.raw_env = raw_env
        model = raw_env.sim.mj_model
        self._foot_site_ids = torch.tensor(
            [model.site(f"robot/{leg}").id for leg in ("FL", "FR", "RL", "RR")],
            dtype=torch.long,
            device=self.device,
        )

    @torch.no_grad()
    def read_physical(self, raw_env) -> torch.Tensor:
        robot = raw_env.scene["robot"]
        data = robot.data
        pos_w = data.root_link_pos_w
        quat_w = data.root_link_quat_w
        lin_w = data.root_link_lin_vel_w
        ang_w = data.root_link_ang_vel_w
        lin_b = data.root_link_lin_vel_b
        ang_b = data.root_link_ang_vel_b
        grav_b = data.projected_gravity_b
        q = data.joint_pos
        dq = data.joint_vel
        feet_pos = data.site_pos_w[:, self._foot_site_ids, :].reshape(-1, 12)

        feet_sensor = raw_env.scene["feet_ground_contact"].data
        foot_force = feet_sensor.force.norm(dim=-1) if hasattr(feet_sensor, "force") else feet_sensor.found.float()
        air = feet_sensor.current_air_time
        contact_t = feet_sensor.current_contact_time
        last_air = feet_sensor.last_air_time
        first_c = raw_env.scene["feet_ground_contact"].compute_first_contact(self.dt).float()

        base_sensor = raw_env.scene["base_ground_contact"].data
        base_force = (
            base_sensor.force.norm(dim=-1).amax(dim=-1, keepdim=True)
            if hasattr(base_sensor, "force")
            else base_sensor.found.float().amax(dim=-1, keepdim=True) * 300.0
        )

        # yaw由quat推导，避免额外传感器差异
        w, x, y, z = quat_w.unbind(-1)
        yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        contact_any = (foot_force > 1.0).any(dim=-1).float()

        out = torch.zeros((pos_w.shape[0], PHYSICAL_DIM), dtype=torch.float32, device=self.device)
        out[:, BASE_POS] = pos_w
        out[:, BASE_QUAT] = quat_w
        out[:, LIN_WORLD] = lin_w
        out[:, ANG_WORLD] = ang_w
        out[:, LIN_BODY] = lin_b
        out[:, ANG_BODY] = ang_b
        out[:, GRAVITY] = grav_b
        out[:, JOINT_POS] = q
        out[:, JOINT_VEL] = dq
        out[:, FEET_POS] = feet_pos
        out[:, FOOT_FORCE] = foot_force
        out[:, BASE_FORCE] = base_force
        out[:, FOOT_AIR] = air
        out[:, FOOT_CONTACT] = contact_t
        out[:, LAST_AIR] = last_air
        out[:, FIRST_CONTACT] = first_c
        out[:, YAW] = yaw
        out[:, CONTACT_ANY] = contact_any
        return out

    def initialize_state(self, physical: torch.Tensor, context: torch.Tensor) -> TaskState:
        n = physical.shape[0]
        memory = torch.zeros((n, self.spec.memory_dim), dtype=torch.float32, device=self.device)
        command = torch.zeros((n, self.spec.command_dim), dtype=torch.float32, device=self.device)
        state = TaskState(physical.clone(), memory, command, context.clone())

        if self.track_map.plane:
            cmd, timer, heading = sample_flat_commands(self.cfg, n, self.device)
            state.command.copy_(cmd)
            state.memory[:, COMMAND_TIMER] = timer
            state.memory[:, HEADING_TARGET] = heading
            state.memory[:, PREV_PROGRESS] = 0.0
        else:
            rel_xy = physical[:, BASE_POS][:, :2] - context[:, CONTEXT_ORIGIN][:, :2]
            prog, _, desired_yaw, _, _, _ = self.track_map.track_metrics(rel_xy, context[:, CONTEXT_TRACK_ID])
            state.memory[:, PREV_PROGRESS] = prog
            state.memory[:, HEADING_TARGET] = desired_yaw
            state.memory[:, COMMAND_TIMER] = 0.0
            from .commands import course_command
            state.command.copy_(course_command(self.cfg, state, physical, self.track_map))

        state.memory[:, STANDING] = 0.0
        state.memory[:, FORWARD] = 1.0
        state.memory[:, COMMAND_OVERRIDE] = 0.0
        return state

    def _scan_world_points(self, physical: torch.Tensor) -> torch.Tensor:
        yaw = physical[:, YAW]
        c, s = torch.cos(yaw), torch.sin(yaw)
        lx = self.scan_local_xy[:, 0]
        ly = self.scan_local_xy[:, 1]
        wx = physical[:, BASE_POS][:, 0:1] + c[:, None] * lx[None, :] - s[:, None] * ly[None, :]
        wy = physical[:, BASE_POS][:, 1:2] + s[:, None] * lx[None, :] + c[:, None] * ly[None, :]
        return torch.stack((wx, wy), dim=-1)  # (B, 187, 2)

    def clean_heightmap(self, state: TaskState) -> torch.Tensor:
        pts = self._scan_world_points(state.physical)
        sup_h = self.surface.height(pts)
        clr_h = self.surface.clearance(pts)
        base_z = state.physical[:, BASE_POS][:, 2:3]
        ground_hm = (base_z - self.cfg.terrain.scan_height_offset_m - sup_h).clamp(-10.0, 10.0)
        return torch.cat((ground_hm, clr_h.clamp(0.0, 1.0)), dim=-1)

    def reset_hm_bias(self, env_ids: torch.Tensor) -> None:
        if not self.apply_hm_dr or self.raw_env is None:
            return
        b = float(getattr(self.cfg.domain_rand, "hm_bias_range", 0.0))
        if b <= 0.0:
            return
        if self._hm_bias_env is None or self._hm_bias_env.shape[0] != self.raw_env.num_envs:
            self._hm_bias_env = torch.zeros((self.raw_env.num_envs, 1), dtype=torch.float32, device=self.device)
        self._hm_bias_env[env_ids] = torch.empty((env_ids.numel(), 1), dtype=torch.float32, device=self.device).uniform_(-b, b)

    def actor_heightmap(self, state: TaskState) -> torch.Tensor:
        hm = self.clean_heightmap(state)
        if not self.apply_hm_dr:
            return hm
        n_pix = HEIGHTMAP_SINGLE_DIM
        g = hm[:, :n_pix]
        c = hm[:, n_pix:]
        b_range = float(getattr(self.cfg.domain_rand, "hm_bias_range", 0.0))
        noise_std = float(getattr(self.cfg.domain_rand, "hm_noise_std", 0.0))
        drop_p = float(getattr(self.cfg.domain_rand, "hm_dropout_prob", 0.0))
        if b_range > 0.0:
            if self._hm_bias_env is not None and self._hm_bias_env.shape[0] == hm.shape[0]:
                bias = self._hm_bias_env
            else:
                bias = torch.empty((hm.shape[0], 1), dtype=hm.dtype, device=hm.device).uniform_(-b_range, b_range)
            g = g + bias
        if noise_std > 0.0:
            g = g + torch.randn_like(g) * noise_std
            c = (c + torch.randn_like(c) * (0.5 * noise_std)).clamp(0.0, 1.0)
        if drop_p > 0.0:
            keep = torch.rand_like(g) >= drop_p
            g = torch.where(keep, g, torch.zeros_like(g))
        return torch.cat((g.clamp(-10.0, 10.0), c), dim=-1)

    def actor_mask(self, state: TaskState) -> torch.Tensor:
        return state.context[:, CONTEXT_EXTEROCEPTIVE_MASK : CONTEXT_EXTEROCEPTIVE_MASK + 1]

    def observe(self, state: TaskState, *, noisy: bool = True) -> torch.Tensor:
        p = state.physical
        q_biased = p[:, JOINT_POS] + state.context[:, CONTEXT_ENCODER_BIAS]
        leg_pos_rel = (q_biased[:, self.leg_idx] - self.default_leg_pos[None, :]) * self.cfg.scales.dof_pos
        dq = p[:, JOINT_VEL] * self.cfg.scales.dof_vel
        # 对观测按leg(12) + wheel(4)分组与obs_noise_std对齐
        dq_ordered = torch.cat((dq[:, self.leg_idx], dq[:, self.wheel_idx]), dim=-1)

        cmd_scaled = torch.stack((
            state.command[:, 0] * self.cfg.scales.lin_vel,
            state.command[:, 1] * self.cfg.scales.lin_vel,
            state.command[:, 2] * self.cfg.scales.ang_vel,
        ), dim=-1)
        obs = torch.cat((
            cmd_scaled,
            p[:, ANG_BODY] * self.cfg.scales.ang_vel,
            p[:, GRAVITY],
            leg_pos_rel,
            dq_ordered,
            state.memory[:, LAST_ACTION],
        ), dim=-1)
        if noisy and self.cfg.noise.add_noise:
            obs = obs + torch.randn_like(obs) * self.obs_noise_std[None, :]
        return obs

    def body_linear_velocity(self, state: TaskState) -> torch.Tensor:
        return state.physical[:, LIN_BODY]

    def tracking_velocity(self, state: TaskState) -> torch.Tensor:
        p = state.physical
        return torch.cat((p[:, LIN_BODY][:, :2], p[:, ANG_BODY][:, 2:3]), dim=-1)

    def world_position(self, state: TaskState) -> torch.Tensor:
        return state.physical[:, BASE_POS]

    def surface_height(self, xy: torch.Tensor) -> torch.Tensor:
        return self.surface.height(xy)

    def physical_features(self, state: TaskState) -> torch.Tensor:
        p = state.physical
        base_xy = p[:, BASE_POS][:, :2]
        sup_z = self.surface.height(base_xy)
        base_h = (p[:, BASE_POS][:, 2] - sup_z).unsqueeze(-1)
        leg_pos_rel = (p[:, JOINT_POS][:, self.leg_idx] - self.default_leg_pos[None, :])
        feet_z = p[:, FEET_POS].reshape(-1, 4, 3)[..., 2] - p[:, BASE_POS][:, 2:3]
        return torch.cat((
            base_h,
            p[:, LIN_BODY],
            p[:, ANG_BODY],
            p[:, GRAVITY],
            leg_pos_rel,
            p[:, JOINT_VEL],
            feet_z,
        ), dim=-1)  # 1+3+3+3+12+16+4 = 42

    def privileged_from_heightmap(self, state: TaskState, heightmap: torch.Tensor) -> torch.Tensor:
        if self.apply_hm_dr:
            heightmap = self.clean_heightmap(state)
        p = state.physical
        feat = self.physical_features(state)
        base_xy = p[:, BASE_POS][:, :2]
        sup_center = self.surface.height(base_xy).unsqueeze(-1)
        clr_center = self.surface.clearance(base_xy).unsqueeze(-1)
        if self.track_map.plane:
            zeros = torch.zeros((p.shape[0], 3), dtype=torch.float32, device=self.device)
            track_feat = zeros
        else:
            rel_xy = base_xy - state.context[:, CONTEXT_ORIGIN][:, :2]
            _, lane_dist, desired_yaw, rem_dist, _, _ = self.track_map.track_metrics(
                rel_xy, state.context[:, CONTEXT_TRACK_ID]
            )
            track_feat = torch.stack((lane_dist, rem_dist, desired_yaw - p[:, YAW]), dim=-1)
        return torch.cat((
            feat,
            sup_center,
            clr_center,
            p[:, FOOT_FORCE],
            p[:, BASE_FORCE],
            p[:, FOOT_AIR],
            p[:, FOOT_CONTACT],
            state.command,
            state.context[:, CONTEXT_PHYSICS],
            heightmap,
            track_feat,
        ), dim=-1)  # 42 + 1 + 1 + 4 + 1 + 4 + 4 + 3 + 20 + 374 + 3 = 457

    def privileged(self, state: TaskState) -> torch.Tensor:
        return self.privileged_from_heightmap(state, self.clean_heightmap(state))

    def clamp_actions(self, state: TaskState, action: torch.Tensor) -> torch.Tensor:
        """对轮毂速度指令施加平滑物理限速调速器：梅花桩与碎砖颗粒坑启用柔和半速轮限(~0.32 m/s)。"""
        global_gov = bool(getattr(self.cfg.control, "wheel_vel_governor_enabled", False))
        stones_gov = bool(getattr(self.cfg.control, "stones_wheel_governor_enabled", False))
        pit_gov = bool(getattr(self.cfg.control, "pit_wheel_governor_enabled", False))
        if self.track_map.plane or (not global_gov and not stones_gov and not pit_gov):
            return action
        p = state.physical
        vx = p[:, LIN_BODY][:, 0]
        dq_w = p[:, JOINT_VEL][:, self.wheel_idx]
        rel_xy = p[:, BASE_POS][:, :2] - state.context[:, CONTEXT_ORIGIN][:, :2]
        tid = state.context[:, CONTEXT_TRACK_ID].long().clamp(0, self.track_map.num_cols - 1)
        prog, _, _, _, _, _ = self.track_map.track_metrics(rel_xy, tid)

        is_beam = self.track_map.is_balance_beam[tid]
        is_stones = self.track_map.is_stepping_stones[tid]
        is_pit = self.track_map.is_brick_bark_pit[tid]
        is_gap = self.track_map.is_gap_assembly[tid]
        is_wall = self.track_map.is_high_wall[tid]
        in_gap_jump = is_gap & (prog > 1.95) & (prog < 2.90)
        in_wall_climb = is_wall & (prog > 0.72) & (prog < 1.52)

        v_cap = torch.full_like(vx, getattr(self.cfg.control, "max_body_speed_m_s", 0.48))
        v_cap = torch.where(
            is_wall,
            torch.full_like(vx, getattr(self.cfg.control, "high_wall_flat_max_body_speed_m_s", 0.45)),
            v_cap,
        )
        v_cap = torch.where(
            is_beam,
            torch.full_like(vx, getattr(self.cfg.control, "beam_max_body_speed_m_s", 0.42)),
            v_cap,
        )
        stones_cap = getattr(self.cfg.control, "stones_max_body_speed_m_s", 0.32)
        v_cap = torch.where(
            is_stones,
            torch.where(prog < 1.05, torch.full_like(vx, max(stones_cap, 0.38)), torch.full_like(vx, stones_cap)),
            v_cap,
        )
        v_cap = torch.where(
            is_pit,
            torch.full_like(vx, getattr(self.cfg.control, "pit_max_body_speed_m_s", 0.33)),
            v_cap,
        )
        v_cap = torch.where(
            in_gap_jump,
            torch.full_like(vx, getattr(self.cfg.control, "gap_jump_max_body_speed_m_s", 1.20)),
            v_cap,
        )
        v_cap = torch.where(
            in_wall_climb,
            torch.full_like(vx, getattr(self.cfg.control, "high_wall_climb_max_body_speed_m_s", 2.00)),
            v_cap,
        )
        beam_step_window = is_beam & (prog > 0.35) & (prog < 1.50)
        v_cap = torch.where(
            beam_step_window,
            torch.full_like(vx, getattr(self.cfg.control, "beam_stepup_max_body_speed_m_s", 0.70)),
            v_cap,
        )

        omega_cap = (v_cap / 0.0704)[:, None]
        v_eff = torch.maximum(vx[:, None], 0.35 * 0.0704 * dq_w)
        delta_v = v_cap[:, None] - v_eff
        pos_headroom = delta_v.clamp(0.0, 0.35)
        neg_headroom = delta_v.clamp(-0.45, 0.0)
        climb_gain = float(getattr(self.cfg.control, "climb_torque_gain", 36.0))
        brake_gain = float(getattr(self.cfg.control, "overspeed_brake_gain", 18.0))
        omega_upper = (omega_cap + climb_gain * pos_headroom + brake_gain * neg_headroom).clamp_min(1.5)
        omega_lower = -omega_cap

        scale = float(self.cfg.control.wheel_action_scale)
        omega_cmd = scale * action[:, 12:16]
        mid = 0.5 * (omega_upper + omega_lower)
        half = 0.5 * (omega_upper - omega_lower).clamp_min(1.0)
        omega_clamped = mid + half * torch.tanh((omega_cmd - mid) / half)
        clamped = torch.cat((action[:, :12], omega_clamped / scale), dim=-1)
        if not global_gov:
            governed = (is_stones & stones_gov) | (is_pit & pit_gov)
            return torch.where(governed[:, None], clamped, action)
        return torch.where(in_wall_climb[:, None], action, clamped)

    def model_input_from_heightmap(
        self, state: TaskState, action: torch.Tensor, heightmap: torch.Tensor
    ) -> torch.Tensor:
        if self.apply_hm_dr:
            heightmap = self.clean_heightmap(state)
        eff_action = self.clamp_actions(state, action)
        return torch.cat((
            self.physical_features(state),
            state.command,
            eff_action,
            state.context[:, CONTEXT_PHYSICS],
            heightmap,
        ), dim=-1)  # 42 + 3 + 16 + 20 + 374 = 455

    def model_input(self, state: TaskState, action: torch.Tensor) -> torch.Tensor:
        return self.model_input_from_heightmap(state, action, self.clean_heightmap(state))

    def supervised_model_input(
        self, state: TaskState, action: torch.Tensor, recorded_current: TaskState
    ) -> torch.Tensor:
        del recorded_current
        return self.model_input(state, action)

    def model_target(self, state: TaskState, next_state: TaskState) -> torch.Tensor:
        return extract_delta(state.physical, next_state.physical)

    def integrate(self, state: TaskState, action: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        del action
        return integrate_physical(state.physical, delta, self.dt, self.kinematics)

    def advance(
        self,
        state: TaskState,
        action: torch.Tensor,
        physical: torch.Tensor,
        *,
        contact_times=None,
    ) -> TaskState:
        del contact_times
        cmd, timer, heading, standing, forward = advance_commands(
            self.cfg, state, physical, self.dt, self.track_map
        )
        memory = torch.empty((physical.shape[0], self.spec.memory_dim), dtype=torch.float32, device=self.device)
        memory[:, LAST_ACTION] = action
        memory[:, COMMAND_TIMER] = timer
        memory[:, HEADING_TARGET] = heading
        memory[:, STANDING] = standing.float()
        memory[:, FORWARD] = forward.float()
        memory[:, COMMAND_OVERRIDE] = state.memory[:, COMMAND_OVERRIDE]
        if self.track_map.plane:
            memory[:, PREV_PROGRESS] = 0.0
        else:
            rel_xy = physical[:, BASE_POS][:, :2] - state.context[:, CONTEXT_ORIGIN][:, :2]
            prog, _, _, _, _, _ = self.track_map.track_metrics(rel_xy, state.context[:, CONTEXT_TRACK_ID])
            memory[:, PREV_PROGRESS] = prog
        return TaskState(physical, memory, cmd, state.context)

    def model_error(
        self,
        current: TaskState,
        predicted: TaskState,
        target: TaskState,
        recorded_current: TaskState,
    ) -> torch.Tensor:
        del recorded_current
        return self.model_target(current, predicted) - self.model_target(current, target)

    def _termination_flags(self, state: TaskState):
        p = state.physical
        tipped = p[:, GRAVITY][:, 2] > self.cfg.termination.max_tilt_gravity_z
        sup_z = self.surface.height(p[:, BASE_POS][:, :2])
        yaw = p[:, YAW]
        fwd = torch.stack((torch.cos(yaw), torch.sin(yaw)), dim=-1)
        base_xy = p[:, BASE_POS][:, :2]
        offsets = (
            -0.35, -0.25, -0.15, -0.05, 0.05, 0.15, 0.25,
            0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75,
        )
        clr_near = self.surface.clearance(base_xy + offsets[0] * fwd)
        for off in offsets[1:]:
            clr_near = torch.minimum(clr_near, self.surface.clearance(base_xy + off * fwd))
        base_h = p[:, BASE_POS][:, 2] - sup_z
        under_overhang = clr_near < self.cfg.termination.overhang_trigger_m
        min_h = torch.where(
            under_overhang,
            torch.full_like(base_h, self.cfg.termination.overhang_min_base_height_m),
            torch.full_like(base_h, self.cfg.termination.min_base_height_m),
        )
        collapsed = base_h < min_h
        if self.track_map.plane:
            goal_reached = torch.zeros_like(tipped)
            out_of_lane = torch.zeros_like(tipped)
        else:
            rel_xy = p[:, BASE_POS][:, :2] - state.context[:, CONTEXT_ORIGIN][:, :2]
            tid = state.context[:, CONTEXT_TRACK_ID].long().clamp(0, self.track_map.num_cols - 1)
            prog, lane_dist, desired_yaw, _, raw_goal, out_of_lane = self.track_map.track_metrics(rel_xy, tid)
            heading_err = torch.atan2(torch.sin(desired_yaw - yaw), torch.cos(desired_yaw - yaw))

            is_clearance = self.track_map.is_clearance_frame[tid]
            is_pit = self.track_map.is_brick_bark_pit[tid]
            under_overhang = under_overhang | (is_clearance & (prog > 0.30) & (prog < 2.30))
            min_h = torch.where(
                under_overhang,
                torch.full_like(base_h, self.cfg.termination.overhang_min_base_height_m),
                torch.where(
                    is_pit,
                    torch.full_like(base_h, 0.105),
                    torch.full_like(base_h, self.cfg.termination.min_base_height_m),
                ),
            )
            collapsed = base_h < min_h

            # 高墙攀爬与 GapAssembly 起跳瞬间适度放宽俯仰容忍，碎砖坑容许上砖堆瞬间俯仰；其余保持严格平衡
            allow_pitch = (
                (self.track_map.is_high_wall[tid] & (prog > 0.80) & (prog < 3.60))
                | (self.track_map.is_gap_assembly[tid] & (prog > 2.20) & (prog < 2.85))
            )
            tilt_thresh = torch.where(
                allow_pitch,
                torch.full_like(p[:, GRAVITY][:, 2], self.cfg.termination.climb_jump_max_tilt_gravity_z),
                torch.where(
                    is_pit,
                    torch.full_like(p[:, GRAVITY][:, 2], -0.55),
                    torch.full_like(p[:, GRAVITY][:, 2], self.cfg.termination.max_tilt_gravity_z),
                ),
            )
            tipped = p[:, GRAVITY][:, 2] > tilt_thresh

            # 平衡木四足必须同时稳行于0.40m桥面正上方（越出±0.20m、低于桥面或离桥抬高>3.5cm立刻判死），梅花桩禁止任何足端落地
            feet_xyz_rel = p[:, FEET_POS].reshape(-1, 4, 3) - state.context[:, CONTEXT_ORIGIN][:, None, :]
            feet_y_rel = feet_xyz_rel[..., 1]
            feet_z_rel = feet_xyz_rel[..., 2]
            foot_touch = p[:, FOOT_FORCE] > 3.0
            is_beam = self.track_map.is_balance_beam[tid]
            max_foot_y = float(getattr(self.cfg.termination, "beam_max_foot_y_m", 0.200))
            min_foot_z = float(self.cfg.termination.beam_min_foot_z_m)
            max_foot_z = float(getattr(self.cfg.termination, "beam_max_foot_z_m", 0.198))

            if getattr(self.cfg.termination, "beam_strict_death", True):
                on_beam_front = is_beam & (prog > 0.95) & (prog <= 1.20)
                front_off = (
                    (feet_y_rel[:, :2].abs() > max_foot_y + 0.004)
                    | (feet_z_rel[:, :2] < min_foot_z - 0.003)
                    | (feet_z_rel[:, :2] > max_foot_z + 0.015)
                ).sum(dim=-1)
                beam_front_fail = on_beam_front & (front_off >= 2)
                on_beam_all4 = is_beam & (prog > 1.20) & (prog < 3.35)
                all4_off = (
                    (feet_y_rel.abs() > max_foot_y)
                    | (feet_z_rel < min_foot_z)
                    | (feet_z_rel > max_foot_z)
                ).sum(dim=-1)
                # 独木桥允许任意时刻最多 1 个轮子离桥/落地；≥2 个轮子离桥立刻判死
                beam_all4_fail = on_beam_all4 & (all4_off >= 2)
                on_beam_rear = is_beam & (prog >= 3.35) & (prog < 3.55)
                rear_off = (
                    (feet_y_rel[:, 2:].abs() > max_foot_y + 0.004)
                    | (feet_z_rel[:, 2:] < min_foot_z - 0.003)
                    | (feet_z_rel[:, 2:] > max_foot_z + 0.015)
                ).sum(dim=-1)
                beam_rear_fail = on_beam_rear & (rear_off >= 2)
                beam_straddle_fail = beam_front_fail | beam_all4_fail | beam_rear_fail
            else:
                on_beam_span_soft = is_beam & (prog > 1.15) & (prog < 3.30)
                beam_straddle_fail = on_beam_span_soft & ((feet_z_rel < 0.115) & foot_touch).any(dim=-1)

            is_stones = self.track_map.is_stepping_stones[tid]
            on_stones_span = is_stones & (prog > 1.05) & (prog < 3.55)
            stone_drop_fail = on_stones_span & ((feet_z_rel < 0.130) & (p[:, FOOT_FORCE] > 5.0)).any(dim=-1)

            is_gap = self.track_map.is_gap_assembly[tid]
            in_gap_cross = is_gap & (prog > 2.26) & (prog < 3.35)
            gap_ground_fail = in_gap_cross & ((feet_z_rel < 0.24) & foot_touch).any(dim=-1)

            clearance_sway_fail = is_clearance & (prog > 0.45) & (prog < 1.95) & ((heading_err.abs() > 0.30) | (lane_dist.abs() > 0.16))

            is_tire = self.track_map.is_tire_array[tid]
            tire_yaw_fail = is_tire & (prog > 0.45) & (prog < 3.05) & (heading_err.abs() > 0.26)

            out_of_lane = out_of_lane | beam_straddle_fail | stone_drop_fail | gap_ground_fail | clearance_sway_fail | tire_yaw_fail

            # 完赛时必须保持机身直立、站姿未塌陷且至少双轮着地
            upright_ok = p[:, GRAVITY][:, 2] < self.cfg.termination.goal_min_upright_gravity_z
            height_ok = base_h >= self.cfg.termination.goal_min_base_height_m
            feet_ok = (p[:, FOOT_CONTACT] > 0.0).sum(dim=-1) >= self.cfg.termination.goal_min_foot_contacts
            goal_reached = raw_goal & ~(tipped | collapsed | out_of_lane) & upright_ok & height_ok & feet_ok
        hard_fail = tipped | collapsed | out_of_lane
        return hard_fail, goal_reached

    def hard_termination(self, state: TaskState) -> torch.Tensor:
        hard_fail, _ = self._termination_flags(state)
        return hard_fail

    def soft_termination(self, state: TaskState) -> torch.Tensor:
        return self.hard_termination(state).float()

    def goal_reached(self, state: TaskState) -> torch.Tensor:
        _, reached = self._termination_flags(state)
        return reached

    def reward_terms(
        self, state: TaskState, action: torch.Tensor, next_state: TaskState, failure: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        hm = self.clean_heightmap(next_state)
        return compute_reward_terms(
            self.cfg,
            state,
            action,
            next_state,
            failure,
            hm,
            self.track_map,
            self.surface,
            self.dt,
            leg_idx=self.leg_idx,
            wheel_idx=self.wheel_idx,
            default_leg_pos=self.default_leg_pos,
            soft_leg_limits=self.soft_leg_limits,
        )

    def reward(
        self, state: TaskState, action: torch.Tensor, next_state: TaskState, failure: torch.Tensor
    ) -> torch.Tensor:
        terms = self.reward_terms(state, action, next_state, failure)
        return self.dt * sum(self.reward_scales[name] * val for name, val in terms.items())

    def replay_selection_from_features(self, features: torch.Tensor, valid: torch.Tensor):
        # features含窗口端点共T+1帧，valid为T步转移有效掩码
        f = features[:, :-1] if features.shape[1] == valid.shape[1] + 1 else features
        tilt = torch.hypot(f[..., 0], f[..., 1])
        speed = f[..., 2:5].norm(dim=-1)
        impact = (f[..., 5] > 50.0).float()
        step_score = (tilt + 0.5 * speed + impact) * valid.float()
        score = step_score.amax(dim=-1)
        worthy = score > 0.35
        return score, worthy
