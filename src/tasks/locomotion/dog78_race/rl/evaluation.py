# Copyright (c) 2026-2027 zh
"""内容：78dog分赛道离线评估，统计赛道完成率、进度与失败率。"""

from __future__ import annotations

import math
from pathlib import Path

import torch

from ..mdp.state_spec import PREV_PROGRESS
from .playback import make_playback


@torch.no_grad()
def evaluate_policy(
    task_id: str,
    checkpoint: str | Path,
    *,
    device: str = "cuda:0",
    num_envs: int = 16,
    seconds: float = 15.0,
) -> dict:
    """在指定分赛道上运行策略评估，返回完成率、推进进度与失败率。"""
    checkpoint = Path(checkpoint).expanduser().resolve()
    env, actor = make_playback(task_id, checkpoint_file=checkpoint, num_envs=num_envs, device=device)
    try:
        dev = env.adapter.device
        torch.manual_seed(env.adapter.cfg.env.seed)
        observations = env.reset()
        steps = math.ceil(seconds / env.adapter.step_dt)
        episodes = 0
        successes = 0
        failures = 0
        timeouts = 0
        prog_sum = 0.0
        max_prog = 0.0
        for _ in range(steps):
            actions = actor(observations)
            observations, _, terminated, truncated, info = env.step(actions)
            final = info["final_state"]
            step_prog = final.memory[:, PREV_PROGRESS]
            max_prog = max(max_prog, float(step_prog.max()))
            done = terminated | truncated
            if done.any():
                episodes += int(done.sum())
                failures += int(terminated.sum())
                succ_mask = truncated & ~terminated & env.adapter.task.goal_reached(final)
                successes += int(succ_mask.sum())
                timeouts += int((truncated & ~terminated & ~succ_mask).sum())
                prog_sum += float(step_prog[done].sum())
        return {
            "task_id": task_id,
            "checkpoint": str(checkpoint),
            "episodes_finished": episodes,
            "successes": successes,
            "failures": failures,
            "timeouts": timeouts,
            "success_rate": float(successes / episodes) if episodes > 0 else 0.0,
            "mean_end_progress_m": float(prog_sum / episodes) if episodes > 0 else max_prog,
            "max_progress_m": max_prog,
        }
    finally:
        env.close()
