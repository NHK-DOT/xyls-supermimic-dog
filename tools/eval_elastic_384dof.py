"""Standalone closed-loop verification & video recording of Dog78-Race-TireArray
on the FULL 384-DoF elastic 165/70R13 tire_array_elastic.xml from NHK-DOT/78dog.
Uses exact 0.5 ms MuJoCo implicitfast physics, 31.7/34.4 Nm asymmetric PD, 9.0 Nm wheels,
and 32.760 kg dog78.
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import imageio.v2 as imageio
import mujoco
import numpy as np
import torch

from src.assets.robots.dog78 import DOG78_DEFAULT_JOINT_POS, DOG78_JOINT_NAMES, DOG78_XML
from src.tasks.locomotion.dog78_race.rl.checkpoints import checkpoint_actor, load_playback_source

ELASTIC_XML = Path("src/assets/terrains/rc2027/xmls/tire_array_elastic.xml")
LEG_IDX = np.array([0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14], dtype=np.int64)
WHEEL_IDX = np.array([3, 7, 11, 15], dtype=np.int64)


def _build_combined_model(stiffness_scale: float = 1.0, damping_scale: float = 1.0) -> mujoco.MjModel:
    # Base spec = dog78 (keeps freejoint top-level cleanly!)
    spec = mujoco.MjSpec.from_file(str(DOG78_XML))
    spec.option.timestep = 0.0005
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    # Load elastic 384-DoF tire array (no freejoint, only 384 slide joints + tendons + skins!)
    tire_spec = mujoco.MjSpec.from_file(str(ELASTIC_XML))
    for g in tire_spec.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            g.friction = [1.0, 0.005, 0.0001]
            g.contype = 1
            g.conaffinity = 1
    if stiffness_scale != 1.0 or damping_scale != 1.0:
        for j in tire_spec.joints:
            if j.type == mujoco.mjtJoint.mjJNT_SLIDE:
                j.stiffness *= stiffness_scale
                j.damping *= damping_scale
        for t in tire_spec.tendons:
            t.stiffness *= stiffness_scale
            t.damping *= damping_scale

    # Attach elastic tire array onto worldbody via frame
    frame = spec.worldbody.add_frame(pos=[0.0, 0.0, 0.0])
    frame.attach_body(tire_spec.worldbody, "tire_", "")
    # Copy material for deformable tire skins
    mat = spec.add_material(name="tire_rubber", rgba=[0.105, 0.113, 0.126, 1.0], specular=0.22, shininess=0.38)
    del mat

    model = spec.compile()
    model.vis.global_.offwidth = 960
    model.vis.global_.offheight = 540
    return model


def _quat_to_rot_and_yaw(q: np.ndarray) -> tuple[np.ndarray, float]:
    w, x, y, z = q
    rot = np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return rot, yaw


def _build_scan_grid(cfg) -> np.ndarray:
    sx, sy = cfg.terrain.scan_size_m
    res = cfg.terrain.scan_resolution_m
    nx = int(round(sx / res)) + 1
    ny = int(round(sy / res)) + 1
    xs = np.linspace(-0.5 * sx, 0.5 * sx, nx) + cfg.terrain.scan_forward_offset_m
    ys = np.linspace(-0.5 * sy, 0.5 * sy, ny)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    return np.column_stack([gx.ravel(), gy.ravel()])  # (187, 2)


def run_eval(checkpoint: Path, video_out: Path | None, seconds: float = 20.0,
             stiffness_scale: float = 1.0, damping_scale: float = 1.0) -> dict:
    source = load_playback_source("Dog78-Race-TireArray", checkpoint)
    cfg = source.cfg
    actor, _ = checkpoint_actor(source.checkpoint)
    device = torch.device("cpu")
    actor = actor.to(device).eval()

    model = _build_combined_model(stiffness_scale=stiffness_scale, damping_scale=damping_scale)
    data = mujoco.MjData(model)

    # Map robot joints & tire slide joints
    rob_jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in DOG78_JOINT_NAMES]
    assert all(j >= 0 for j in rob_jids), f"Missing robot joints: {rob_jids}"
    rob_qpos_adr = np.array([model.jnt_qposadr[j] for j in rob_jids], dtype=np.int64)
    rob_dof_adr = np.array([model.jnt_dofadr[j] for j in rob_jids], dtype=np.int64)

    tire_jids = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE]
    tire_qpos_adr = np.array([model.jnt_qposadr[j] for j in tire_jids], dtype=np.int64)

    base_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    base_jnt = model.body_jntadr[base_bid]
    base_qpos_adr = model.jnt_qposadr[base_jnt]
    base_dof_adr = model.jnt_dofadr[base_jnt]

    # Set initial pose
    default_q = np.array([DOG78_DEFAULT_JOINT_POS[n] for n in DOG78_JOINT_NAMES], dtype=np.float64)
    default_leg = default_q[LEG_IDX]
    mujoco.mj_resetData(model, data)
    data.qpos[base_qpos_adr:base_qpos_adr + 3] = [-1.75, 0.0, 0.37612]
    data.qpos[base_qpos_adr + 3:base_qpos_adr + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[rob_qpos_adr] = default_q
    mujoco.mj_forward(model, data)

    # Ideal raycast model (tire array only, synced with elastic deflections!)
    ray_model = mujoco.MjModel.from_xml_path(str(ELASTIC_XML))
    ray_model.geom_group[:] = (ray_model.geom_contype | ray_model.geom_conaffinity) != 0
    ray_data = mujoco.MjData(ray_model)
    ray_mask = np.array([1, 1, 0, 0, 0, 0], dtype=np.uint8)
    scan_xy = _build_scan_grid(cfg)

    # Policy history buffer (10 x 53)
    hist = torch.zeros((1, 10, 53), dtype=torch.float32, device=device)
    last_action = np.zeros(16, dtype=np.float32)

    dt = model.opt.timestep
    decim = 40  # 40 * 0.5 ms = 20 ms (50 Hz)
    n_steps = int(round(seconds / (dt * decim)))
    speed_cmd = float(cfg.commands.track_play_speeds.get("tire_array", 0.28))

    # Renderer if recording video
    renderer = None
    writer = None
    if video_out is not None:
        video_out.parent.mkdir(parents=True, exist_ok=True)
        renderer = mujoco.Renderer(model, height=540, width=960)
        writer = imageio.get_writer(str(video_out), fps=50, codec="libx264", quality=8)
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
        cam.trackbodyid = base_bid
        cam.distance = 2.1
        cam.elevation = -20.0
        cam.azimuth = 65.0

    # Metrics
    max_deflection_mm = 0.0
    max_x = -1.75
    min_gz = 1.0
    max_gz = -1.0
    reached_goal = False
    failed = False
    vxs, herrs, lanes, tilts, zs = [], [], [], [], []
    # Match robot actuator PD
    kp = float(cfg.control.leg_stiffness)
    kd = float(cfg.control.leg_damping)
    drv_lim = float(cfg.control.leg_drive_effort_limit)
    brk_lim = float(cfg.control.leg_effort_limit)
    w_kd = float(cfg.control.wheel_damping)
    w_lim = float(cfg.control.wheel_effort_limit)
    leg_scale = float(cfg.control.leg_action_scale)
    whl_scale = float(cfg.control.wheel_action_scale)

    for step in range(n_steps):
        pos = data.qpos[base_qpos_adr:base_qpos_adr + 3]
        quat = data.qpos[base_qpos_adr + 3:base_qpos_adr + 7]
        rot, yaw = _quat_to_rot_and_yaw(quat)
        ang_b = rot.T @ data.qvel[base_dof_adr + 3:base_dof_adr + 6]
        lin_b = rot.T @ data.qvel[base_dof_adr:base_dof_adr + 3]
        grav_b = rot.T @ np.array([0.0, 0.0, -1.0])
        q_cur = data.qpos[rob_qpos_adr]
        dq_cur = data.qvel[rob_dof_adr]

        # Command toward (1.75, 0.0)
        rem_x = 1.75 - pos[0]
        target_pt = np.array([min(pos[0] + cfg.commands.lookahead_m, 1.75), 0.0])
        des_yaw = math.atan2(target_pt[1] - pos[1], target_pt[0] - pos[0])
        herr = math.atan2(math.sin(des_yaw - yaw), math.cos(des_yaw - yaw))
        yaw_rate = max(-cfg.commands.max_yaw_rate, min(cfg.commands.max_yaw_rate, cfg.commands.heading_stiffness * herr))
        yaw_ratio = min(1.0, abs(yaw_rate) / max(float(cfg.commands.max_yaw_rate), 1e-4))
        spd = speed_cmd * (1.0 - 0.65 * yaw_ratio)
        if rem_x < 0.25:
            spd = min(spd, 0.35)
        cmd = np.array([spd * max(0.0, math.cos(herr)), spd * math.sin(herr) * 0.35, yaw_rate], dtype=np.float32)

        # Proprioception (53-dim matching reference_task.py)
        leg_rel = (q_cur[LEG_IDX] - default_leg) * cfg.scales.dof_pos
        dq_ord = np.concatenate([dq_cur[LEG_IDX], dq_cur[WHEEL_IDX]]) * cfg.scales.dof_vel
        obs = np.concatenate([
            np.array([cmd[0] * cfg.scales.lin_vel, cmd[1] * cfg.scales.lin_vel, cmd[2] * cfg.scales.ang_vel]),
            ang_b * cfg.scales.ang_vel,
            grav_b,
            leg_rel,
            dq_ord,
            last_action,
        ]).astype(np.float32)
        obs_t = torch.from_numpy(obs).view(1, 1, 53)
        if step == 0:
            hist = obs_t.repeat(1, 10, 1)
        else:
            hist = torch.cat([hist[:, 1:, :], obs_t], dim=1)

        # Update raycast terrain state from live 384-DoF elastic tire positions
        ray_data.qpos[:] = data.qpos[tire_qpos_adr]
        mujoco.mj_fwdPosition(ray_model, ray_data)
        c, s = math.cos(yaw), math.sin(yaw)
        wx = pos[0] + c * scan_xy[:, 0] - s * scan_xy[:, 1]
        wy = pos[1] + s * scan_xy[:, 0] + c * scan_xy[:, 1]
        sup_h = np.zeros(len(scan_xy), dtype=np.float32)
        ray_dir = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        for i in range(len(scan_xy)):
            p0 = np.array([wx[i], wy[i], pos[2] + 0.50], dtype=np.float64)
            dist = mujoco.mj_ray(ray_model, ray_data, p0, ray_dir, ray_mask, 1, -1, None)
            sup_h[i] = max(0.0, (p0[2] - dist)) if dist >= 0.0 else 0.0
        ground_hm = np.clip(pos[2] - cfg.terrain.scan_height_offset_m - sup_h, -10.0, 10.0).astype(np.float32)
        clr_hm = np.ones_like(ground_hm, dtype=np.float32)
        hm_t = torch.from_numpy(np.concatenate([ground_hm, clr_hm]).astype(np.float32)).view(1, 374)
        mask_t = torch.ones((1, 1), dtype=torch.float32)

        with torch.no_grad():
            action = actor(hist, hm_t, mask_t)[0].numpy().astype(np.float32)
        last_action = action.copy()
        leg_target = default_leg + action[:12] * leg_scale
        wheel_target = action[12:16] * whl_scale

        # Step physics 40 x 0.5 ms with exact asymmetric PD (31.7 drive / 34.4 brake, 9.0 wheel)
        for _ in range(decim):
            q_s = data.qpos[rob_qpos_adr]
            dq_s = data.qvel[rob_dof_adr]
            data.qfrc_applied[:] = 0.0
            for k, idx in enumerate(LEG_IDX):
                tau = kp * (leg_target[k] - q_s[idx]) - kd * dq_s[idx]
                lim = brk_lim if (tau * dq_s[idx]) < 0.0 else drv_lim
                data.qfrc_applied[rob_dof_adr[idx]] = max(-lim, min(lim, tau))
            for k, idx in enumerate(WHEEL_IDX):
                tau = w_kd * (wheel_target[k] - dq_s[idx])
                data.qfrc_applied[rob_dof_adr[idx]] = max(-w_lim, min(w_lim, tau))
            mujoco.mj_step(model, data)

        # Record metrics
        tire_z = data.qpos[tire_qpos_adr]
        defl = float(-np.min(tire_z)) * 1000.0
        if defl > max_deflection_mm:
            max_deflection_mm = defl
        max_x = max(max_x, float(pos[0]))
        gz = float(grav_b[2])
        min_gz = min(min_gz, gz)
        max_gz = max(max_gz, gz)
        vxs.append(float(lin_b[0]))
        herrs.append(abs(math.degrees(herr)))
        lanes.append(abs(float(pos[1])))
        tilts.append(math.degrees(math.acos(max(-1.0, min(1.0, -gz)))))
        zs.append(float(pos[2]))

        if writer is not None:
            renderer.update_scene(data, camera=cam)
            writer.append_data(renderer.render())

        if gz > cfg.termination.max_tilt_gravity_z or pos[2] < 0.16:
            failed = True
            break
        if math.hypot(pos[0] - 1.75, pos[1]) <= 0.35 or pos[0] >= 1.60:
            reached_goal = True
            # Record 25 extra settle frames
            if writer is not None:
                for _ in range(25):
                    for _ in range(decim):
                        mujoco.mj_step(model, data)
                    renderer.update_scene(data, camera=cam)
                    writer.append_data(renderer.render())
            break

    if writer is not None:
        writer.close()
        renderer.close()

    return {
        "reached_goal": reached_goal,
        "failed": failed,
        "time_s": (step + 1) * 0.02,
        "max_x": max_x,
        "max_deflection_mm": max_deflection_mm,
        "mean_vx": float(np.mean(vxs)),
        "mean_herr_deg": float(np.mean(herrs)),
        "mean_lane_m": float(np.mean(lanes)),
        "max_lane_m": float(np.max(lanes)),
        "mean_tilt_deg": float(np.mean(tilts)),
        "max_tilt_deg": float(np.max(tilts)),
        "com_z_std_mm": float(np.std(zs) * 1000.0),
        "max_gz": max_gz,
        "stiffness_scale": stiffness_scale,
        "damping_scale": damping_scale,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--video-out", type=Path, default=None)
    p.add_argument("--seconds", type=float, default=20.0)
    p.add_argument("--stiffness", type=float, default=1.0)
    p.add_argument("--damping", type=float, default=1.0)
    args = p.parse_args()
    res = run_eval(args.checkpoint, args.video_out, seconds=args.seconds,
                   stiffness_scale=args.stiffness, damping_scale=args.damping)
    print("ELASTIC_384DOF_RESULT:", res, flush=True)


if __name__ == "__main__":
    main()
