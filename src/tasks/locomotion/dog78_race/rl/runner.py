# Copyright (c) 2026-2027 zh
"""内容：78dog分赛道SuperMimic训练Runner与检查点快照管理。"""

from __future__ import annotations

from dataclasses import asdict, fields
import json
from pathlib import Path

from agents.supermimic.config import ExecutionConfig
from agents.supermimic.runner import SuperMimicRunner
from src.config.dog78 import Dog78RaceCfg

from ..config.loading import algorithm_config
from .transition_adapter import make_dog78_race_env


class Dog78RaceRunner(SuperMimicRunner):
    """继承SuperMimicRunner，注入Dog78环境适配器并维护task_config.json。"""

    def __init__(
        self,
        cfg: Dog78RaceCfg,
        *,
        device: str = "cuda:0",
        log_dir: str | Path | None = None,
        checkpoint: str | Path | None = None,
    ):
        self.cfg = cfg
        adapter = make_dog78_race_env(cfg, device=device)
        execution = ExecutionConfig(**{f.name: getattr(cfg.runner, f.name) for f in fields(ExecutionConfig)})
        super().__init__(
            adapter,
            algorithm_config(cfg),
            log_dir=log_dir,
            control_enabled=cfg.runner.enable_control_updates,
            execution=execution,
        )
        self.adapter = adapter
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            (self.log_dir / "task_config.json").write_text(
                json.dumps({"config": cfg.to_dict()}, indent=2, default=str),
                encoding="utf-8",
            )
        if checkpoint is not None:
            self.load(checkpoint)

    def learn(self, iterations: int | None = None, *, save_interval: int | None = None) -> list[dict]:
        total = self.cfg.runner.max_iterations if iterations is None else iterations
        interval = self.cfg.runner.save_interval if save_interval is None else save_interval
        if interval <= 0:
            interval = total
        self.target_iteration = self.iteration + total
        history: list[dict] = []
        remaining = total
        while remaining > 0:
            chunk = min(interval, remaining)
            history.extend(super().learn(chunk))
            remaining -= chunk
            if self.log_dir is not None:
                self.save(self.log_dir / f"model_{self.iteration}.pt")
        return history


def make_dog78_race_runner(
    cfg: Dog78RaceCfg,
    *,
    device: str = "cuda:0",
    log_dir: str | Path | None = None,
    checkpoint: str | Path | None = None,
) -> Dog78RaceRunner:
    return Dog78RaceRunner(cfg, device=device, log_dir=log_dir, checkpoint=checkpoint)
