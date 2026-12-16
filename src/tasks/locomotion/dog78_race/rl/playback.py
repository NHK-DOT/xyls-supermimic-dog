# Copyright (c) 2026-2027 zh
"""内容：78dog分赛道策略播放与视频录制封装，兼容scripts/play.py与SuperMimicVideoRecorder接口。"""

from __future__ import annotations

from pathlib import Path

import torch

from src.tasks.locomotion.sdog_supermimic.rl.playback import (
    NullCommandManager,
    SuperMimicPlayEnv as _BasePlayEnv,
    SuperMimicVideoRecorder,
)

from ..config.train_cfg import TASK_MODES
from ..mdp.state_spec import YAW
from .checkpoints import build_playback_policy, load_playback_source
from .transition_adapter import Dog78TransitionAdapter


class _DualHeightmapVisualizer:
    """把78dog实际使用的支撑高度场(青色)与低矮净空顶高(橙色)叠加到调试渲染器。"""

    def __init__(self, adapter):
        self.adapter = adapter

    @torch.no_grad()
    def debug_vis(self, visualizer):
        task = self.adapter.task
        state = self.adapter.get_state()
        positions = task.world_position(state)
        yaws = state.physical[:, YAW]
        x, y = task.scan_local_xy.unbind(-1)
        for env_idx in visualizer.get_env_indices(self.adapter.num_envs):
            yaw = yaws[env_idx]
            xy = torch.stack((yaw.cos() * x - yaw.sin() * y, yaw.sin() * x + yaw.cos() * y), -1) + positions[env_idx, :2]
            sup_z = task.surface.height(xy)
            clr_z = task.surface.clearance(xy)
            radius = 0.5 * visualizer.meansize
            for pt in torch.cat((xy, sup_z[:, None]), -1).cpu().numpy():
                visualizer.add_sphere(pt, radius=radius, color=(0.0, 1.0, 1.0, 1.0))
            low_mask = clr_z < 0.45
            if low_mask.any():
                for pt in torch.cat((xy[low_mask], clr_z[low_mask, None]), -1).cpu().numpy():
                    visualizer.add_sphere(pt, radius=radius, color=(1.0, 0.45, 0.0, 1.0))


class _DictRewardManager:
    """兼容Dog78RaceCfg字典形式reward.scales的播放奖励记录器。"""

    def __init__(self, adapter):
        self.adapter = adapter
        self._episode_sums = {
            name: adapter._episode_reward_sums[name].clone() for name in adapter._reward_names
        }
        self.rates = {name: torch.zeros(adapter.num_envs, device=adapter.device) for name in adapter._reward_names}

    def update(self, before, actions, step_result) -> None:
        final = step_result.final_state
        terms = self.adapter.task.reward_terms(before, actions, final, step_result.terminated.float())
        scales = self.adapter.task.reward_scales
        dt = self.adapter.step_dt
        self.rates = {name: scales[name] * val for name, val in terms.items()}
        for name, rate in self.rates.items():
            self._episode_sums[name].add_(dt * rate)

    def reset(self, state=None, env_ids=None) -> dict:
        del state
        if not len(self._episode_sums):
            return {}
        ids = slice(None) if env_ids is None else env_ids
        length_s = self.adapter.cfg.env.episode_length_s
        summary = {
            f"Episode_Reward/{name}": self._episode_sums[name][ids].mean().item() / length_s
            for name in self._episode_sums
        }
        for total in self._episode_sums.values():
            total[ids] = 0.0
        return summary

    def get_active_iterable_terms(self, env_idx):
        return [(name, [values[env_idx].item()]) for name, values in self.rates.items()]

    def get_visualizable_terms(self):
        return []


class _RaceCommandManager(NullCommandManager):
    """兼容Dog78RaceCfg平地与赛道播放的轻量命令显示/覆盖管理器。"""

    def __init__(self, adapter):
        super().__init__()
        self.active_terms = ["twist"]
        self.adapter = adapter
        self._command = None

    def update(self):
        return False

    def get_active_iterable_terms(self, env_idx):
        return [("twist", self.adapter.get_state().command[env_idx].cpu().tolist())]


class SuperMimicPlayEnv(_BasePlayEnv):
    """兼容scripts/play.py的78dog播放环境封装。"""

    def __init__(self, adapter, *, show_heightmap: bool = False):
        super().__init__(adapter)
        self.reward_manager = _DictRewardManager(adapter)
        self.command_manager = _RaceCommandManager(adapter)
        if show_heightmap:
            adapter.raw_env.manager_visualizers["heightmap"] = _DualHeightmapVisualizer(adapter)
        elif "heightmap" in adapter.raw_env.manager_visualizers:
            del adapter.raw_env.manager_visualizers["heightmap"]


def make_playback(
    task_id: str,
    *,
    checkpoint_file: str | Path | None = None,
    agent: str = "trained",
    num_envs: int | None = None,
    device: str = "cpu",
    render_mode=None,
    video_height: int | None = None,
    video_width: int | None = None,
    no_terminations: bool = False,
    show_heightmap: bool = False,
):
    """返回已重置的78dog播放环境与确定性策略函数，接口与sdog_supermimic对齐。"""
    if task_id not in TASK_MODES:
        raise ValueError(f"Unsupported task_id '{task_id}'")
    track_name = TASK_MODES[task_id]
    dummy_action = {"trained": None, "zero": torch.zeros, "random": torch.rand}[agent]
    source = load_playback_source(task_id, checkpoint_file) if agent == "trained" else None
    cfg = source.cfg if source is not None else None
    if cfg is not None:
        cfg.terrain.track_name = track_name
    adapter = Dog78TransitionAdapter(
        cfg,
        device=device,
        play=True,
        render_mode=render_mode,
        track_name=track_name,
        num_envs=num_envs if num_envs is not None else 1,
        video_height=video_height,
        video_width=video_width,
        no_terminations=no_terminations,
    )
    model = build_playback_policy(source, adapter) if source is not None else None
    env = SuperMimicPlayEnv(adapter, show_heightmap=show_heightmap)
    env.reset()

    @torch.no_grad()
    def policy(observations):
        if model is not None:
            return model(observations)
        shape = (adapter.num_envs, adapter.task.spec.action_dim)
        actions = dummy_action(shape, device=adapter.device)
        return actions if agent == "zero" else 2 * actions - 1

    return env, policy


def make_playback_env(
    task_id: str,
    *,
    checkpoint_file: str | Path | None = None,
    agent: str = "trained",
    num_envs: int | None = None,
    device: str = "cpu",
    video: bool = False,
    video_length: int = 200,
    video_height: int | None = None,
    video_width: int | None = None,
    no_terminations: bool = False,
    show_heightmap: bool = False,
):
    """按需装配视频录制器，供scripts/play.py或离线录像脚本使用。"""
    checkpoint = Path(checkpoint_file).expanduser().resolve() if checkpoint_file is not None else None
    env, policy = make_playback(
        task_id,
        checkpoint_file=checkpoint,
        agent=agent,
        num_envs=num_envs,
        device=device,
        render_mode="rgb_array" if video else None,
        video_height=video_height,
        video_width=video_width,
        no_terminations=no_terminations,
        show_heightmap=show_heightmap,
    )
    if not video:
        return env, policy
    video_root = checkpoint.parent if checkpoint is not None else Path.cwd()
    recorder = SuperMimicVideoRecorder(
        env,
        video_folder=video_root / "videos" / "play",
        step_trigger=lambda step: step == 0,
        video_length=video_length,
        disable_logger=True,
    )
    print("[INFO] Recording videos during play.")
    return recorder, policy
