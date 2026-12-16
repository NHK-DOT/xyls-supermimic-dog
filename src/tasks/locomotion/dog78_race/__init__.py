# Copyright (c) 2026-2027 zh
"""内容：导出78dog分赛道SuperMimic环境与训练Runner工厂。"""

from __future__ import annotations


def make_dog78_race_env(*args, **kwargs):
    from .rl import make_dog78_race_env as factory

    return factory(*args, **kwargs)


def make_dog78_race_runner(*args, **kwargs):
    from .rl import make_dog78_race_runner as factory

    return factory(*args, **kwargs)


__all__ = ["make_dog78_race_env", "make_dog78_race_runner"]
