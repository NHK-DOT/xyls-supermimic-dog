# Copyright (c) 2026-2027 zh
"""内容：读取dog78_race外部配置快照并组装SuperMimic算法参数。"""

from __future__ import annotations

from dataclasses import fields
import json
from pathlib import Path

from agents.supermimic.config import SuperMimicConfig
from src.config.dog78 import Dog78RaceCfg
from src.tasks.locomotion.sdog_supermimic.config.loading import apply_settings


def load_task_config(path: Path):
    """读取task_config.json并还原Dog78RaceCfg。"""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    settings = payload["config"] if "config" in payload else payload
    cfg = Dog78RaceCfg()
    default_scales = dict(cfg.reward.scales)
    complete = "config" in payload or set(cfg.to_dict()).issubset(settings)
    apply_settings(cfg, settings, replace_mappings=complete)
    for k, v in default_scales.items():
        cfg.reward.scales.setdefault(k, v)
    return cfg, payload


def algorithm_config(cfg: Dog78RaceCfg) -> SuperMimicConfig:
    """将任务侧驱动参数合入SuperMimicConfig。"""
    driver = cfg.runner.driver
    values = {field.name: getattr(cfg.algo, field.name) for field in fields(SuperMimicConfig)}
    values.update(
        driver_frac=driver.frac,
        expert_frac=driver.expert_frac,
        driver_fade=tuple(driver.fade_iterations),
    )
    return SuperMimicConfig(**values)
