# Copyright (c) 2026-2027 zh
"""内容：dog78_race训练命令行参数与9个注册任务映射（平地 + 7条切片赛道 + 联合训练）。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_MODES: dict[str, str] = {
    "Dog78-Race-Flat": "flat",
    "Dog78-Race-BalanceBeam": "balance_beam",
    "Dog78-Race-HighWall": "high_wall",
    "Dog78-Race-SteppingStones": "stepping_stones",
    "Dog78-Race-ClearanceFrame": "clearance_frame",
    "Dog78-Race-GapAssembly": "gap_assembly",
    "Dog78-Race-TireArray": "tire_array",
    "Dog78-Race-BrickBarkPit": "brick_bark_pit",
    "Dog78-Race-All": "all",
}


@dataclass
class Dog78RaceTrainConfig:
    """暴露给train.py / play.py的78dog分赛道训练参数。"""

    track_name: str = "all"
    device: str = "cuda:0"
    num_envs: int | None = None
    max_iterations: int | None = None
    seed: int | None = None
    log_root_dir: str | None = None
    run_name: str | None = None
    checkpoint: str | None = None
    config_file: str | None = None
    save_interval: int | None = None
    eval_interval: int | None = None
    wm_updates: int | None = None
    horizon: int | None = None
    replay_capacity: int | None = None
    cuda_graph: bool | None = None
    wm_compile: bool | None = None
    actor_bf16: bool | None = None
    critic_bf16: bool | None = None
    wm_bf16: bool | None = None
    fused_adam: bool | None = None

    @classmethod
    def for_task(cls, task_id: str) -> Dog78RaceTrainConfig:
        if task_id not in TASK_MODES:
            raise ValueError(f"Unsupported task ID '{task_id}'")
        return cls(track_name=TASK_MODES[task_id])

    def build_race_cfg(self):
        from src.config.dog78 import make_dog78_race_cfg
        from .loading import load_task_config

        if self.config_file is not None:
            cfg, _ = load_task_config(Path(self.config_file).expanduser().resolve())
            cfg.terrain.track_name = self.track_name
        else:
            cfg = make_dog78_race_cfg(self.track_name)
        if self.num_envs is not None:
            cfg.env.num_envs = self.num_envs
        if self.max_iterations is not None:
            cfg.runner.max_iterations = self.max_iterations
        if self.seed is not None:
            cfg.env.seed = self.seed
        if self.save_interval is not None:
            cfg.runner.save_interval = self.save_interval
        if self.eval_interval is not None:
            cfg.runner.eval_interval = self.eval_interval
        if self.wm_updates is not None:
            cfg.algo.wm_updates = self.wm_updates
        if self.horizon is not None:
            cfg.algo.horizon = self.horizon
        if self.replay_capacity is not None:
            cfg.algo.replay_capacity = self.replay_capacity
        for key in ("cuda_graph", "wm_compile", "actor_bf16", "critic_bf16", "wm_bf16", "fused_adam"):
            val = getattr(self, key)
            if val is not None:
                setattr(cfg.runner, key, val)
        return cfg
