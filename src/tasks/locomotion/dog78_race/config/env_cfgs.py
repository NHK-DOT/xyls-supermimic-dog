# Copyright (c) 2026-2027 zh
"""内容：原地解析并构造dog78_race各切片赛道环境配置。"""

from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg

from src.config.dog78 import Dog78RaceCfg, make_dog78_race_cfg
from ..dog78_race_env_cfg import make_dog78_race_env_cfg


def resolve_dog78_race_cfg(
    race_cfg: Dog78RaceCfg | None = None, *, play: bool = False, track_name: str | None = None,
) -> Dog78RaceCfg:
    """解析78dog分赛道配置并应用播放覆盖。"""
    cfg = race_cfg if race_cfg is not None else make_dog78_race_cfg(track_name or "all")
    if track_name is not None:
        cfg.terrain.track_name = track_name
    if play:
        cfg.noise.add_noise = False
        cfg.teacher.exteroceptive_dropout = 0.0
    return cfg


def dog78_race_env_cfg(
    play: bool = False, *, race_cfg: Dog78RaceCfg | None = None, track_name: str | None = None,
) -> ManagerBasedRlEnvCfg:
    """构造MjLab仿真配置。"""
    cfg = resolve_dog78_race_cfg(race_cfg, play=play, track_name=track_name)
    env_cfg = make_dog78_race_env_cfg(cfg)
    if play:
        del env_cfg.terminations["time_out"]
    return env_cfg
