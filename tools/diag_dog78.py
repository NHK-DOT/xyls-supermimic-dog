# Copyright (c) 2026-2027 zh
"""内容：离线逐帧诊断指定78dog检查点在赛道上的失败原因（倾覆/塌身/越界/踩地面）。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.runtime import configure_dependency_warnings

configure_dependency_warnings()

import torch

from src.tasks.locomotion.dog78_race.mdp.state_spec import (
    BASE_FORCE,
    BASE_POS,
    CONTEXT_ORIGIN,
    CONTEXT_TRACK_ID,
    FEET_POS,
    FOOT_FORCE,
    GRAVITY,
    PREV_PROGRESS,
)
from src.tasks.locomotion.dog78_race.rl.playback import make_playback


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task_id")
    parser.add_argument("ckpt_glob")
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    ckpts = sorted(Path("logs/supermimic/dog78_race").glob(args.ckpt_glob))
    if not ckpts:
        raise FileNotFoundError(f"No ckpt matching {args.ckpt_glob}")
    ckpt = ckpts[-1]
    print(f"Inspecting {ckpt}", flush=True)

    env, pol = make_playback(args.task_id, checkpoint_file=ckpt, num_envs=4, device=args.device)
    try:
        obs = env.reset()
        t = env.adapter.task
        for s in range(args.steps):
            obs, _, term, trunc, info = env.step(pol(obs))
            f = info["final_state"]
            p = f.physical
            sup = t.surface.height(p[:, BASE_POS][:, :2])
            bh = p[:, BASE_POS][:, 2] - sup
            clr = t.actor_heightmap(f)[:, 187:].amin(dim=-1)
            rel_xy = p[:, BASE_POS][:, :2] - f.context[:, CONTEXT_ORIGIN][:, :2]
            tid = f.context[:, CONTEXT_TRACK_ID].long()
            prog, ld, _, _, raw_goal, ool = t.track_map.track_metrics(rel_xy, tid)
            fz = p[:, FEET_POS].reshape(-1, 4, 3)[..., 2] - f.context[:, CONTEXT_ORIGIN][:, 2:3]
            if term.any() or trunc.any() or s % 10 == 0:
                gz = p[:, GRAVITY][:, 2]
                bf = p[:, BASE_FORCE].squeeze(-1)
                print(
                    f"step={s:3d} prog={prog[0]:.3f} bh={bh[0]:.3f} gz={gz[0]:.3f} "
                    f"ld={ld[0]:.3f} clr={clr[0]:.3f} bf={bf[0]:.1f} fz={fz[0].round(decimals=3).tolist()} "
                    f"term={term.tolist()} trunc={trunc.tolist()}",
                    flush=True,
                )
            if term.any() or trunc.any():
                break
    finally:
        env.close()


if __name__ == "__main__":
    main()
