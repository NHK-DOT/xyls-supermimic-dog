# Copyright (c) 2026-2027 zh
"""内容：78dog世界模型持久化封装，独立保存与恢复模型检查点。"""

from __future__ import annotations

from pathlib import Path

import torch

from agents.supermimic.interfaces import AlgorithmSpec
from agents.supermimic.world_model import WorldModelTrainer

from ..config.loading import algorithm_config
from ..mdp.state_spec import SPEC


class Dog78WorldModel(WorldModelTrainer):
    """封装SuperMimic WorldModelTrainer以读写dog78_race检查点。"""

    def __init__(self, cfg, task, *, device="cpu", bf16=True):
        super().__init__(task, algorithm_config(cfg), device=device, bf16=bf16)
        self.cfg = cfg

    @classmethod
    def from_checkpoint(cls, checkpoint_file: str | Path, task, *, device="cpu", bf16=False):
        payload = torch.load(Path(checkpoint_file).expanduser().resolve(), map_location="cpu", weights_only=False)
        spec = AlgorithmSpec(**payload["spec"])
        if spec.semantic_id != SPEC.semantic_id:
            raise ValueError(f"Incompatible semantic_id: {spec.semantic_id} != {SPEC.semantic_id}")
        trainer = cls(task.cfg, task, device=device, bf16=bf16)
        trainer.model.load_state_dict(payload["world_model"], strict=True)
        return trainer
