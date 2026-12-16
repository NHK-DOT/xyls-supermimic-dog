# Copyright (c) 2026-2027 zh
"""内容：恢复dog78_race SuperMimic检查点与策略并导出部署产物。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from agents.supermimic.config import SuperMimicConfig
from agents.supermimic.export import export_policy
from agents.supermimic.interfaces import AlgorithmSpec
from agents.supermimic.policy import make_actor
from src.config.dog78 import Dog78RaceCfg

from ..config.loading import load_task_config
from ..mdp.reference_task import Dog78RaceTaskModel
from .deployment import deployment_metadata


@dataclass(frozen=True)
class PlaybackSource:
    """独立加载的训练配置快照与CPU检查点。"""

    cfg: Dog78RaceCfg
    checkpoint: dict


def load_playback_source(task_id: str, checkpoint_file: str | Path) -> PlaybackSource:
    del task_id
    path = Path(checkpoint_file).expanduser().resolve()
    cfg, _ = load_task_config(path.parent / "task_config.json")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    return PlaybackSource(cfg, checkpoint)


def checkpoint_actor(checkpoint: dict):
    if checkpoint["format"] != "supermimic_proof_teacher_v2":
        raise ValueError("Incompatible SuperMimic checkpoint format")
    spec = AlgorithmSpec(**checkpoint["spec"])
    algorithm = SuperMimicConfig(**checkpoint["config"])
    actor = make_actor(spec, algorithm, Dog78RaceTaskModel.observation_term_dims)
    actor.load_state_dict(checkpoint["actor"], strict=True)
    return actor.eval().requires_grad_(False), algorithm


class _PlaybackActor(torch.nn.Module):
    """把SuperMimicPlayEnv观测字典解包为ProofTeacherActor三输入。"""

    def __init__(self, actor: torch.nn.Module):
        super().__init__()
        self.actor = actor

    def forward(self, observations: dict):
        return self.actor(
            observations["history"],
            observations["heightmap"],
            observations["exteroceptive_mask"],
        )


def build_playback_policy(source: PlaybackSource, adapter) -> torch.nn.Module:
    policy, _ = checkpoint_actor(source.checkpoint)
    return _PlaybackActor(policy).eval().to(adapter.device)


def export_checkpoint(checkpoint_path: str | Path, directory: str | Path, *, iteration: int | None = None):
    path = Path(checkpoint_path).expanduser().resolve()
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    actor, algorithm = checkpoint_actor(checkpoint)
    cfg, _ = load_task_config(path.parent / "task_config.json")
    iteration = checkpoint["iteration"] if iteration is None else iteration
    metadata = deployment_metadata(cfg, algorithm=algorithm)
    metadata["source_network_precision"] = "bf16" if checkpoint["execution"]["actor_bf16"] else "fp32"
    return export_policy(actor, Path(directory).expanduser().resolve(), iteration=iteration, metadata=metadata)
