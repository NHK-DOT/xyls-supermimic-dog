# Copyright (c) 2026-2027 zh
"""内容：dog78_race任务MDP子包导出。"""

from .reference_task import Dog78RaceTaskModel
from .state_spec import SPEC
from .terrains import PlaneSurface, RaceTrackMap, Rc2027Surface

__all__ = ["Dog78RaceTaskModel", "PlaneSurface", "RaceTrackMap", "Rc2027Surface", "SPEC"]
