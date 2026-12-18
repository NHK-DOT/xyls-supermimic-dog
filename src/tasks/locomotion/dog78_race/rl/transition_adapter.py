# Copyright (c) 2026-2027 zh
"""
内容：
    连接MjLab底层78dog仿真与SuperMimic CollectionEnv，统一处理赛道归属、
    进度奖励、越线/跌倒终止、终点完成结束及回合成功率统计。
"""

from __future__ import annotations

import os
from types import MethodType

import torch
from mjlab.envs import ManagerBasedRlEnv

from agents.supermimic.interfaces import EnvStep
from src.tasks.locomotion.sdog_supermimic.rl.constant_graph import configure_reset_constant_graph
from src.tasks.locomotion.sdog_supermimic.rl.mjlab_step import step_manual_reset

from ..config.env_cfgs import resolve_dog78_race_cfg
from ..dog78_race_env_cfg import make_dog78_race_env_cfg
from ..mdp.reference_task import Dog78RaceTaskModel
from ..mdp.state_spec import (
    ANG_BODY,
    BASE_POS,
    COMMAND_OVERRIDE,
    CONTEXT_COM,
    CONTEXT_ENCODER_BIAS,
    CONTEXT_EXTEROCEPTIVE_MASK,
    CONTEXT_FRICTION,
    CONTEXT_ORIGIN,
    CONTEXT_SPEED,
    CONTEXT_TRACK_ID,
    PREV_PROGRESS,
)
from ..mdp.terrains import PlaneSurface, RaceTrackMap, Rc2027Surface


class Dog78TransitionAdapter:
    """78dog分赛道真机采集适配器，严格区分赛道完成(truncated)与失败(terminated)。"""

    def __init__(
        self,
        cfg=None,
        *,
        device: str = "cpu",
        play: bool = False,
        render_mode=None,
        track_name: str | None = None,
        num_envs: int | None = None,
        video_height: int | None = None,
        video_width: int | None = None,
        no_terminations: bool = False,
    ):
        self.cfg = resolve_dog78_race_cfg(cfg, play=play, track_name=track_name)
        if num_envs is not None:
            self.cfg.env.num_envs = num_envs
        if play:
            torch.manual_seed(self.cfg.env.seed)
        self.play = play
        self.no_terminations = no_terminations
        self.map = RaceTrackMap(self.cfg, device=device)

        env_cfg = make_dog78_race_env_cfg(self.cfg)
        if play:
            del env_cfg.terminations["time_out"]
        if no_terminations:
            env_cfg.terminations = {}
        if video_height is not None:
            env_cfg.viewer.height = video_height
        if video_width is not None:
            env_cfg.viewer.width = video_width

        self.raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)
        configure_reset_constant_graph(self.raw_env)
        self.raw_env.step = MethodType(step_manual_reset, self.raw_env)

        self.num_envs = self.raw_env.num_envs
        self.robot = self.raw_env.scene["robot"]
        self.device = self.robot.data.joint_pos.device
        terrain = self.raw_env.scene.terrain
        self.map.to_device(self.device) if hasattr(self.map, "to_device") else None
        if self.map.device != self.device:
            self.map = RaceTrackMap(self.cfg, device=self.device)
        if not self.map.plane:
            self.map.bind(terrain.terrain_origins)
            self.track_ids = terrain.terrain_types.clone().long()
        else:
            self.track_ids = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)

        self.surface = (
            PlaneSurface(device=self.device)
            if self.map.plane
            else Rc2027Surface.from_model(self.raw_env.sim.mj_model, self.cfg, self.map, device=self.device)
        )
        self.task = Dog78RaceTaskModel(
            self.cfg,
            self.robot.data.default_joint_pos[0].clone(),
            self.robot.data.soft_joint_pos_limits[0].clone(),
            self.surface,
            self.map,
            device=self.device,
        )
        self.task.bind_env(self.raw_env)

        self.foot_geom_id = self.raw_env.sim.mj_model.geom("robot/FL_foot_collision").id
        self.base_body_id = self.raw_env.sim.mj_model.body("robot/base").id
        self.nominal_body_ipos = torch.as_tensor(
            self.raw_env.sim.mj_model.body_ipos[self.base_body_id].copy(), device=self.device
        )
        self.context_version = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._state = None
        self._play_commands = None
        self.last_metrics = {}
        self._reward_names = tuple(self.task.reward_scales)
        self._episode_reward_sums = {
            name: torch.zeros(self.num_envs, device=self.device) for name in self._reward_names
        }

    @property
    def step_dt(self) -> float:
        return self.raw_env.step_dt

    def get_state(self):
        return self._state.detached_clone()

    @torch.no_grad()
    def set_play_commands(self, commands=None) -> None:
        if commands is None:
            self._play_commands = None
            if self._state is not None:
                self._state.memory[:, COMMAND_OVERRIDE] = 0.0
            return
        values = torch.as_tensor(commands, dtype=torch.float32, device=self.device)
        if values.shape == (3,):
            values = values.unsqueeze(0).expand(self.num_envs, -1)
        self._play_commands = values.clone()
        if self._state is not None:
            self._state.command.copy_(self._play_commands)
            self._state.memory[:, COMMAND_OVERRIDE] = 1.0

    def _context(self, ids: torch.Tensor) -> torch.Tensor:
        context = torch.zeros((ids.numel(), self.task.spec.context_dim), dtype=torch.float32, device=self.device)
        friction = self.raw_env.sim.model.geom_friction
        context[:, CONTEXT_FRICTION] = (
            friction[ids, self.foot_geom_id, 0] if friction.ndim == 3 else friction[self.foot_geom_id, 0]
        )
        ipos = self.raw_env.sim.model.body_ipos
        context[:, CONTEXT_COM] = (
            (ipos[ids, self.base_body_id] if ipos.ndim == 3 else ipos[self.base_body_id]) - self.nominal_body_ipos
        )
        context[:, CONTEXT_ENCODER_BIAS] = self.robot.data.encoder_bias[ids]
        context[:, CONTEXT_ORIGIN] = self.raw_env.scene.env_origins[ids]
        context[:, CONTEXT_TRACK_ID] = self.track_ids[ids].float()

        if self.map.plane or self.play:
            context[:, CONTEXT_EXTEROCEPTIVE_MASK] = 1.0
        else:
            enabled = torch.rand(ids.numel(), device=self.device) >= self.cfg.teacher.exteroceptive_dropout
            context[:, CONTEXT_EXTEROCEPTIVE_MASK] = enabled.float()

        if self.map.plane:
            base_speed = (
                self.cfg.commands.play_speed
                if self.play
                else (
                    self.cfg.commands.speed_range[0]
                    + (self.cfg.commands.speed_range[1] - self.cfg.commands.speed_range[0])
                    * torch.rand(ids.numel(), device=self.device)
                )
            )
            context[:, CONTEXT_SPEED] = base_speed
        else:
            tids = self.track_ids[ids].tolist()
            speeds = torch.empty(ids.numel(), dtype=torch.float32, device=self.device)
            for idx, col in enumerate(tids):
                tname = self.map.track_names[min(int(col), len(self.map.track_names) - 1)]
                if self.play:
                    speeds[idx] = self.cfg.commands.track_play_speeds[tname]
                else:
                    lo, hi = self.cfg.commands.track_speed_ranges[tname]
                    speeds[idx] = lo + (hi - lo) * torch.rand((), device=self.device)
            context[:, CONTEXT_SPEED] = speeds
        return context

    def _reset_rows(self, ids: torch.Tensor) -> None:
        self.raw_env.reset(env_ids=ids)
        if os.environ.get("DOG78_BEAM_RSI") == "1" and not self.play and self.cfg.terrain.track_name == "balance_beam":
            rsi_mask = torch.rand(ids.numel(), device=self.device) < 0.55
            if rsi_mask.any():
                rsi_ids = ids[rsi_mask]
                origins = self.raw_env.scene.env_origins[rsi_ids]
                root_state = self.robot.data.default_root_state[rsi_ids].clone()
                root_state[:, 0] = origins[:, 0] + torch.empty(rsi_ids.numel(), device=self.device).uniform_(0.90, 2.25)
                root_state[:, 1] = origins[:, 1] + torch.empty(rsi_ids.numel(), device=self.device).uniform_(-0.015, 0.015)
                root_state[:, 2] = origins[:, 2] + 0.675
                yaw_r = torch.empty(rsi_ids.numel(), device=self.device).uniform_(-0.03, 0.03)
                root_state[:, 3] = torch.cos(0.5 * yaw_r)
                root_state[:, 4:6] = 0.0
                root_state[:, 6] = torch.sin(0.5 * yaw_r)
                root_state[:, 7:] = 0.0
                self.robot.write_root_state_to_sim(root_state, env_ids=rsi_ids)
                beam_q = torch.tensor(
                    [-0.175, 0.25, -0.58, 0.0, 0.175, 0.25, -0.58, 0.0, -0.175, -0.25, 0.58, 0.0, 0.175, -0.25, 0.58, 0.0],
                    dtype=root_state.dtype,
                    device=self.device,
                ).unsqueeze(0).expand(rsi_ids.numel(), -1)
                self.robot.write_joint_state_to_sim(beam_q, torch.zeros_like(beam_q), env_ids=rsi_ids)
                self.raw_env.sim.forward()
                self.raw_env.scene.update(0.0)
        physical = self.task.read_physical(self.raw_env)
        context = self._context(ids)
        reset_state = self.task.initialize_state(physical[ids], context)
        if self._play_commands is not None:
            reset_state.command.copy_(self._play_commands[ids])
            reset_state.memory[:, COMMAND_OVERRIDE] = 1.0
        if self._state is None:
            self._state = reset_state.detached_clone()
        else:
            self._state.data[ids] = reset_state.data
        self.context_version[ids] += 1
        for values in self._episode_reward_sums.values():
            values[ids] = 0.0

    @torch.no_grad()
    def reset(self, env_ids=None):
        ids = torch.arange(self.num_envs, device=self.device) if env_ids is None else env_ids
        self._reset_rows(ids)
        self.last_metrics = {}
        return self._state.detached_clone()

    @torch.no_grad()
    def step(self, actions: torch.Tensor) -> EnvStep:
        before = self._state
        versions = self.context_version.clone()
        exec_actions = self.task.clamp_actions(before, actions)
        _, _, _, raw_truncated, _ = self.raw_env.step(exec_actions)
        physical = self.task.read_physical(self.raw_env)
        final = self.task.advance(before, actions, physical)
        if self._play_commands is not None:
            final.command.copy_(self._play_commands)

        if self.no_terminations:
            hard_fail = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            goal_reached = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            truncated = raw_truncated.clone()
        else:
            hard_fail = self.task.hard_termination(final)
            goal_reached = self.task.goal_reached(final)
            truncated = raw_truncated.clone() | goal_reached
        terminated = hard_fail

        terms = self.task.reward_terms(before, actions, final, hard_fail.float())
        dt = self.task.dt
        reward = dt * sum(self.task.reward_scales[name] * val for name, val in terms.items())
        for name in self._reward_names:
            self._episode_reward_sums[name].add_(dt * self.task.reward_scales[name] * terms[name])

        velocity = self.task.tracking_velocity(final)
        lin_err = velocity[:, :2] - before.command[:, :2]
        ang_err = velocity[:, 2] - before.command[:, 2]
        metrics = {f"reward/{name}": val.float().mean() for name, val in terms.items()}
        metrics.update(
            tracking_linear_mse=lin_err.square().sum(-1).mean(),
            tracking_angular_mse=ang_err.square().mean(),
            action_rms=actions.square().mean().sqrt(),
            exteroceptive_fraction=self.task.actor_mask(before).mean(),
            base_height=self.task.physical_features(final)[:, 0].mean(),
            fast_yaw=(final.physical[:, ANG_BODY][:, 2].abs() > 3.0).float().mean(),
            mean_progress_m=final.memory[:, PREV_PROGRESS].mean(),
        )

        self._state = final.detached_clone()
        done = terminated | truncated
        done_ids = done.nonzero().flatten()
        if done_ids.numel():
            for name in self._reward_names:
                metrics[f"episode_reward/{name}"] = (
                    self._episode_reward_sums[name][done_ids].mean() / self.cfg.env.episode_length_s
                )
            metrics["episode/success_rate"] = (goal_reached[done_ids] & ~hard_fail[done_ids]).float().mean()
            metrics["episode/failure_rate"] = hard_fail[done_ids].float().mean()
            metrics["episode/timeout_rate"] = (raw_truncated[done_ids] & ~goal_reached[done_ids] & ~hard_fail[done_ids]).float().mean()
            metrics["episode/mean_progress_m"] = final.memory[done_ids, PREV_PROGRESS].mean()
            if not self.map.plane and self.map.num_cols > 1:
                tids = self.track_ids[done_ids]
                for col, tname in enumerate(self.map.track_names):
                    mask = tids == col
                    if mask.any():
                        metrics[f"success/{tname}"] = (goal_reached[done_ids][mask] & ~hard_fail[done_ids][mask]).float().mean()
            self._reset_rows(done_ids)

        self.last_metrics = metrics
        return EnvStep(final, self._state, reward, terminated, truncated, versions)

    def curriculum_state_dict(self) -> dict:
        return {"control_steps": int(self.raw_env.common_step_counter)}

    def load_curriculum_state_dict(self, state: dict) -> None:
        self.raw_env.common_step_counter = int(state["control_steps"])

    def resume_progress(self, iteration: int) -> None:
        self.raw_env.common_step_counter = int(iteration)

    def close(self) -> None:
        self.raw_env.close()


def make_dog78_race_env(
    cfg=None,
    *,
    device: str = "cpu",
    play: bool = False,
    render_mode=None,
    track_name: str | None = None,
    num_envs: int | None = None,
    video_height: int | None = None,
    video_width: int | None = None,
    no_terminations: bool = False,
):
    return Dog78TransitionAdapter(
        cfg,
        device=device,
        play=play,
        render_mode=render_mode,
        track_name=track_name,
        num_envs=num_envs,
        video_height=video_height,
        video_width=video_width,
        no_terminations=no_terminations,
    )
