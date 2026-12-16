# Copyright (c) 2026-2027 zh
"""内容：导出78dog分赛道配置解析、外部快照读取与训练任务模式映射。"""

from .env_cfgs import dog78_race_env_cfg, resolve_dog78_race_cfg
from .loading import algorithm_config, load_task_config
from .train_cfg import TASK_MODES, Dog78RaceTrainConfig

__all__ = [
    "TASK_MODES",
    "Dog78RaceTrainConfig",
    "algorithm_config",
    "dog78_race_env_cfg",
    "load_task_config",
    "resolve_dog78_race_cfg",
]
