# Copyright (c) 2026-2027 zh
"""
内容：
    dog78_race训练CLI入口，注册平地、7条切片赛道及联合赛道任务。
"""

from __future__ import annotations

import tyro

from .config.train_cfg import Dog78RaceTrainConfig
from .rl import training


def train_main(task_id: str, remaining_args: list[str]) -> None:
    """解析命令行参数并启动78dog SuperMimic分赛道训练。"""
    default_cfg = Dog78RaceTrainConfig.for_task(task_id)
    cfg = tyro.cli(
        Dog78RaceTrainConfig,
        default=default_cfg,
        args=remaining_args,
        prog=f"train.py {task_id}",
    )
    training.launch_training(task_id, cfg)
