# Copyright (c) 2026-2027 zh
"""内容：验证78dog收紧机械限位与自碰撞后的站姿/下蹲无碰撞性，及分赛道奖励/终止接口。"""

from __future__ import annotations

from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.runtime import configure_dependency_warnings

configure_dependency_warnings()

import mujoco
import torch

from src.assets.robots.dog78 import DOG78_DEFAULT_JOINT_POS, DOG78_XML
from src.tasks.locomotion.dog78_race.rl.transition_adapter import Dog78TransitionAdapter


def _check_self_collision_xml() -> None:
    model = mujoco.MjModel.from_xml_path(str(DOG78_XML))
    data = mujoco.MjData(model)

    # 1. 名义站姿下检查自碰撞（未设地面，所有contact必为自碰撞）
    mujoco.mj_resetData(model, data)
    for jname, val in DOG78_DEFAULT_JOINT_POS.items():
        jid = model.joint(jname).id
        data.qpos[model.jnt_qposadr[jid]] = val
    mujoco.mj_forward(model, data)
    stand_self = [(model.geom(c.geom1).name, model.geom(c.geom2).name) for c in data.contact[: data.ncon]]
    print(f"STAND_SELF_CONTACTS={stand_self}", flush=True)
    if stand_self:
        raise RuntimeError(f"Unexpected self-contacts in stand pose: {stand_self}")

    # 2. 限高框下蹲姿态检查自碰撞（hip外展0.40, thigh 1.28, calf -2.55）
    crouch = {
        "FL_hip_joint": 0.40, "FL_thigh_joint": 1.28, "FL_calf_joint": -2.55,
        "FR_hip_joint": -0.40, "FR_thigh_joint": 1.28, "FR_calf_joint": -2.55,
        "RL_hip_joint": 0.40, "RL_thigh_joint": -1.28, "RL_calf_joint": 2.55,
        "RR_hip_joint": -0.40, "RR_thigh_joint": -1.28, "RR_calf_joint": 2.55,
    }
    mujoco.mj_resetData(model, data)
    for jname, val in crouch.items():
        jid = model.joint(jname).id
        data.qpos[model.jnt_qposadr[jid]] = val
    mujoco.mj_forward(model, data)
    crouch_self = [(model.geom(c.geom1).name, model.geom(c.geom2).name) for c in data.contact[: data.ncon]]
    print(f"CROUCH_SELF_CONTACTS={crouch_self}", flush=True)
    if crouch_self:
        raise RuntimeError(f"Unexpected self-contacts in crouch pose: {crouch_self}")


def _check_adapters(device: str) -> None:
    for track in ("flat", "balance_beam", "high_wall", "clearance_frame"):
        adapter = Dog78TransitionAdapter(device=device, track_name=track, num_envs=8)
        try:
            state = adapter.reset()
            hm = adapter.task.actor_heightmap(state)
            priv = adapter.task.privileged(state)
            step_res = adapter.step(torch.zeros((8, 16), device=adapter.device))
            terms = adapter.task.reward_terms(
                state,
                torch.zeros((8, 16), device=adapter.device),
                step_res.final_state,
                step_res.terminated.float(),
            )
            print(
                f"ADAPTER_OK {track}: hm={tuple(hm.shape)} priv={tuple(priv.shape)} "
                f"term_keys={len(terms)} fail={int(step_res.terminated.sum())}",
                flush=True,
            )
        finally:
            adapter.close()


if __name__ == "__main__":
    _check_self_collision_xml()
    _check_adapters("cuda:0" if torch.cuda.is_available() else "cpu")
    print("VERIFY_STRICT_PASSED", flush=True)
