# Copyright (c) 2026-2027 zh
"""内容：78dog分赛道SuperMimic训练入口，解析CLI配置并启动运行。"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from mjlab.utils.torch import configure_torch_backends

from src.runtime import configure_cuda_libdevice

from ..config.train_cfg import TASK_MODES, Dog78RaceTrainConfig
from .runner import make_dog78_race_runner


def launch_training(task_id: str, cfg: Dog78RaceTrainConfig) -> None:
    """配置GPU后端与日志目录，启动78dog SuperMimic训练循环。"""
    if task_id not in TASK_MODES:
        raise ValueError(f"Unknown task_id '{task_id}'")
    configure_torch_backends()
    configure_cuda_libdevice()

    race_cfg = cfg.build_race_cfg()
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    suffix = f"_{cfg.run_name}" if cfg.run_name is not None else f"_{race_cfg.terrain.track_name}"
    log_root = (
        Path(cfg.log_root_dir).expanduser().resolve()
        if cfg.log_root_dir is not None
        else Path("logs") / "supermimic" / "dog78_race"
    )
    log_dir = log_root / f"{timestamp}{suffix}"
    runner = make_dog78_race_runner(
        race_cfg,
        device=cfg.device,
        log_dir=log_dir,
        checkpoint=cfg.checkpoint,
    )
    try:
        runner.learn(race_cfg.runner.max_iterations)
    finally:
        runner.close()
