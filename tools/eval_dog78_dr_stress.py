# Copyright (c) 2026-2027 zh
"""泛摩擦力、地形/高度图随机化与综合扰动盲测评估脚本（覆盖全部7条障碍赛道模型）。"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.runtime import configure_dependency_warnings

configure_dependency_warnings()

import numpy as np
import torch
from src.tasks.locomotion.dog78_race.mdp.state_spec import (
    BASE_FORCE,
    BASE_POS,
    CONTEXT_COM,
    CONTEXT_ENCODER_BIAS,
    CONTEXT_FRICTION,
    CONTEXT_ORIGIN,
    CONTEXT_TRACK_ID,
    PREV_PROGRESS,
)
from src.tasks.locomotion.dog78_race.rl.playback import make_playback

TRACK_SPECS = (
    ("Dog78-Race-BalanceBeam", "checkpoints/dog78_race/01_balance_beam_v8/model_525.pt"),
    ("Dog78-Race-HighWall", "checkpoints/dog78_race/02_high_wall_v10/model_900.pt"),
    ("Dog78-Race-SteppingStones", "checkpoints/dog78_race/03_stepping_stones_v10/model_600.pt"),
    ("Dog78-Race-ClearanceFrame", "checkpoints/dog78_race/04_clearance_frame_v7/model_250.pt"),
    ("Dog78-Race-GapAssembly", "checkpoints/dog78_race/05_gap_assembly_v8/model_700.pt"),
    ("Dog78-Race-TireArray", "checkpoints/dog78_race/06_tire_array_v9/model_300.pt"),
    ("Dog78-Race-BrickBarkPit", "checkpoints/dog78_race/07_brick_bark_pit_v7/model_1000.pt"),
)

# Each scenario: friction range (on BOTH feet & terrain!), CoM scale, encoder bias scale,
# heightmap Gaussian noise (m), per-env heightmap bias (m), heightmap dropout frac,
# velocity push amplitude (m/s) and interval (steps @ 50Hz), and terrain-geom z-offset noise (m, if supported).
SCENARIOS = {
    "nominal": {
        "fric": (0.50, 1.30),
        "com_mult": 1.0,
        "enc_mult": 1.0,
        "hm_noise": 0.0,
        "hm_bias": 0.0,
        "hm_drop": 0.0,
        "push_vel": 0.0,
        "push_steps": 0,
    },
    "low_fric": {
        "fric": (0.25, 0.45),
        "com_mult": 1.0,
        "enc_mult": 1.0,
        "hm_noise": 0.0,
        "hm_bias": 0.0,
        "hm_drop": 0.0,
        "push_vel": 0.0,
        "push_steps": 0,
    },
    "ice_fric": {
        "fric": (0.15, 0.25),
        "com_mult": 1.0,
        "enc_mult": 1.0,
        "hm_noise": 0.0,
        "hm_bias": 0.0,
        "hm_drop": 0.0,
        "push_vel": 0.0,
        "push_steps": 0,
    },
    "high_fric": {
        "fric": (1.40, 2.20),
        "com_mult": 1.0,
        "enc_mult": 1.0,
        "hm_noise": 0.0,
        "hm_bias": 0.0,
        "hm_drop": 0.0,
        "push_vel": 0.0,
        "push_steps": 0,
    },
    "terrain_hm_dr": {
        "fric": (0.50, 1.30),
        "com_mult": 1.0,
        "enc_mult": 1.0,
        "hm_noise": 0.025,
        "hm_bias": 0.030,
        "hm_drop": 0.10,
        "push_vel": 0.0,
        "push_steps": 0,
    },
    "wide_fric_terrain_dr": {
        "fric": (0.30, 1.80),
        "com_mult": 2.0,
        "enc_mult": 2.0,
        "hm_noise": 0.020,
        "hm_bias": 0.025,
        "hm_drop": 0.08,
        "push_vel": 0.25,
        "push_steps": 150,
    },
}


def _apply_friction_and_dr(env, sc: dict, num_envs: int, dev: torch.device) -> tuple[torch.Tensor, float]:
    """Override per-env foot + terrain friction, CoM shift, and encoder bias cleanly."""
    sim_model = env.adapter.raw_env.sim.model
    mj_model = env.adapter.raw_env.sim.mj_model

    f_lo, f_hi = sc["fric"]
    # Sample per-env sliding friction
    mu = torch.empty((num_envs,), device=dev).uniform_(f_lo, f_hi)
    # Apply to ALL non-visual collision geoms if geom_friction has env batch dim
    gf = sim_model.geom_friction
    # Also ensure feet/terrain friction is applied cleanly
    # (in mjlab/mujoco_warp geom_friction is (num_envs, ngeom, 3))
    if gf.ndim == 3 and gf.shape[0] == num_envs:
        coll_ids = [
            gid for gid in range(mj_model.ngeom)
            if (mj_model.geom_contype[gid] != 0 or mj_model.geom_conaffinity[gid] != 0)
        ]
        # Scale terrain/obstacle geoms + set robot feet geoms directly
        for gid in coll_ids:
            gname = mj_model.geom(gid).name or ""
            if "foot" in gname or "wheel" in gname:
                gf[:, gid, 0] = mu
            else:
                # Multiply obstacle/floor nominal friction ratio relative to 0.8~1.0
                nom = float(mj_model.geom_friction[gid, 0])
                scale = (mu / 0.85).clamp(0.15, 2.5)
                gf[:, gid, 0] = (nom * scale).clamp(f_lo * 0.8, max(f_hi * 1.2, 2.4))
    else:
        # Fallback: set global foot friction
        for gid in range(mj_model.ngeom):
            gname = mj_model.geom(gid).name or ""
            if "foot" in gname or "wheel" in gname:
                gf[gid, 0] = mu.mean()

    # Scale robot.data.encoder_bias and sim_model.body_ipos directly so auto-resets inherit DR cleanly
    st = env.adapter.get_state()
    if sc["enc_mult"] != 1.0:
        robot = env.adapter.raw_env.scene["robot"]
        robot.data.encoder_bias[:] = robot.data.encoder_bias * sc["enc_mult"]
        st.context[:, CONTEXT_ENCODER_BIAS] = robot.data.encoder_bias
    st.context[:, CONTEXT_FRICTION] = mu
    if sc["com_mult"] != 1.0:
        st.context[:, CONTEXT_COM] = st.context[:, CONTEXT_COM] * sc["com_mult"]
        base_bid = env.adapter.base_body_id
        if hasattr(sim_model, "body_ipos") and sim_model.body_ipos.ndim == 3:
            nom_ipos = env.adapter.nominal_body_ipos
            sim_model.body_ipos[:, base_bid, :] = nom_ipos[None, :] + st.context[:, CONTEXT_COM]

    # Heightmap per-env constant bias
    hm_bias = torch.zeros((num_envs, 1), device=dev)
    if sc["hm_bias"] > 0.0:
        hm_bias.uniform_(-sc["hm_bias"], sc["hm_bias"])
    # Override base_com only via sim_model.body_ipos when supported; ensure DR friction stays applied after reset()
    return hm_bias, float(mu.mean().item())


def _perturb_heightmap(hm: torch.Tensor, sc: dict, hm_bias: torch.Tensor) -> torch.Tensor:
    out = hm.clone()
    n_pix = 187
    if sc["hm_bias"] > 0.0:
        out[:, :n_pix] = out[:, :n_pix] + hm_bias
    if sc["hm_noise"] > 0.0:
        out[:, :n_pix] = out[:, :n_pix] + torch.randn_like(out[:, :n_pix]) * sc["hm_noise"]
        # Mild clearance noise too
        out[:, n_pix:] = (out[:, n_pix:] + torch.randn_like(out[:, n_pix:]) * (0.5 * sc["hm_noise"])).clamp(0.0, 1.0)
    if sc["hm_drop"] > 0.0:
        keep = torch.rand_like(out[:, :n_pix]) >= sc["hm_drop"]
        # Dropped rays fall back to neutral local mean or 0.0
        out[:, :n_pix] = torch.where(keep, out[:, :n_pix], torch.zeros_like(out[:, :n_pix]))
    return out


def _apply_velocity_push(env, push_vel: float, dev: torch.device) -> None:
    robot = env.adapter.raw_env.scene["robot"]
    # Root lin velocity is stored in sim data qvel[:3]
    sim_data = env.adapter.raw_env.sim.data
    base_jnt = env.adapter.raw_env.sim.mj_model.body_jntadr[env.adapter.base_body_id]
    dof_adr = env.adapter.raw_env.sim.mj_model.jnt_dofadr[base_jnt]
    n = env.adapter.num_envs
    dv = torch.empty((n, 2), device=dev).uniform_(-push_vel, push_vel)
    sim_data.qvel[:, dof_adr:dof_adr + 2] += dv
    env.adapter.raw_env.sim.forward()


@torch.no_grad()
def eval_scenario(task_id: str, ckpt: Path, scenario: str, device: str, num_envs: int, seconds: float) -> dict:
    sc = SCENARIOS[scenario]
    env, actor = make_playback(task_id, checkpoint_file=ckpt, num_envs=num_envs, device=device)
    try:
        dev = env.adapter.device
        torch.manual_seed(42)
        obs = env.reset()
        hm_bias, mean_mu = _apply_friction_and_dr(env, sc, num_envs, dev)

        # Patch task.actor_heightmap cleanly for terrain-perception DR (reward & termination still use TRUE surface!)
        task = env.adapter.task
        if sc["hm_noise"] > 0.0 or sc["hm_bias"] > 0.0 or sc["hm_drop"] > 0.0:
            orig_hm_fn = task.actor_heightmap

            def _noisy_hm(state, _orig=orig_hm_fn, _sc=sc, _bias=hm_bias):
                return _perturb_heightmap(_orig(state), _sc, _bias)

            task.actor_heightmap = _noisy_hm
            # Refresh current observation heightmap from patched method
            obs = env.adapter.observe_policy(env.adapter.get_state()) if hasattr(env.adapter, "observe_policy") else obs
        call_actor = actor

        steps = math.ceil(seconds / env.adapter.step_dt)
        episodes = successes = failures = timeouts = 0
        prog_sum = max_prog = 0.0
        col_sum = lane_sum = 0.0
        alive_steps = 0
        tmap = task.track_map
        origin = env.adapter.raw_env.scene.env_origins[:num_envs]

        for s in range(steps):
            if sc["push_vel"] > 0.0 and sc["push_steps"] > 0 and s > 0 and (s % sc["push_steps"] == 0):
                _apply_velocity_push(env, sc["push_vel"], dev)
            # Re-sample hm_bias on reset envs if any happened last step
            actions = call_actor(obs)
            obs, _, terminated, truncated, info = env.step(actions)
            final = info["final_state"]
            p = final.physical
            col_sum += float((p[:, BASE_FORCE].squeeze(-1) > 20.0).float().mean().item())
            if not tmap.plane:
                rel_xy = p[:, BASE_POS][:, :2] - final.context[:, CONTEXT_ORIGIN][:, :2]
                tid_t = final.context[:, CONTEXT_TRACK_ID].long().clamp(0, tmap.num_cols - 1)
                _, ldist, _, _, _, _ = tmap.track_metrics(rel_xy, tid_t)
                lane_sum += float(ldist.abs().mean().item())
            alive_steps += 1
            step_prog = final.memory[:, PREV_PROGRESS]
            max_prog = max(max_prog, float(step_prog.max()))
            done = terminated | truncated
            if done.any():
                episodes += int(done.sum())
                failures += int(terminated.sum())
                succ_mask = truncated & ~terminated & task.goal_reached(final)
                successes += int(succ_mask.sum())
                timeouts += int((truncated & ~terminated & ~succ_mask).sum())
                prog_sum += float(step_prog[done].sum())
        return {
            "task_id": task_id,
            "scenario": scenario,
            "mean_mu": round(mean_mu, 3),
            "episodes": episodes,
            "successes": successes,
            "failures": failures,
            "timeouts": timeouts,
            "rate": round(float(successes / episodes), 4) if episodes > 0 else 0.0,
            "mean_prog": round(float(prog_sum / episodes), 3) if episodes > 0 else round(max_prog, 3),
            "col_frac": round(col_sum / max(alive_steps, 1), 3),
            "mean_lane_m": round(lane_sum / max(alive_steps, 1), 3),
        }
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS.keys()))
    args = parser.parse_args()

    target_tasks = set(args.tasks) if args.tasks else None
    results = []
    for task_id, ckpt_rel in TRACK_SPECS:
        if target_tasks and task_id not in target_tasks:
            continue
        ckpt = Path(ckpt_rel).resolve()
        for sc_name in args.scenarios:
            res = eval_scenario(task_id, ckpt, sc_name, args.device, args.num_envs, args.seconds)
            results.append(res)
            print("DR_RES:", json.dumps(res, ensure_ascii=False), flush=True)
    print("DR_DONE", flush=True)


if __name__ == "__main__":
    main()
