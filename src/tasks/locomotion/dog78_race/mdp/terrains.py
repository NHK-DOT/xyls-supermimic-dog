# Copyright (c) 2026-2027 zh
"""
内容：
    基于mj_ray实现27rc-dog-race原物件的双层栅格化（支撑面support_h与限高净空clearance_h），
    并提供多赛道路径航点进度、偏离距离与终点完成判断。
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import mujoco
import numpy as np
import torch
import torch.nn.functional as F

from src.assets.terrains.rc2027 import TILE_SIZE, TRACK_NAMES, TRACK_SPECS


class PlaneSurface:
    """平地表面查询：支撑高度恒0，净空高度恒1.0m。"""

    def __init__(self, device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        self.plane = True

    def height(self, xy: torch.Tensor) -> torch.Tensor:
        return torch.zeros(xy.shape[:-1], dtype=torch.float32, device=self.device)

    def clearance(self, xy: torch.Tensor) -> torch.Tensor:
        return torch.ones(xy.shape[:-1], dtype=torch.float32, device=self.device)


class Rc2027Surface:
    """缓存27rc-dog-race任意网格/旋转框/悬空障碍的双通道高度图，热路径仅做Torch双线性采样。"""

    def __init__(self, support_h: torch.Tensor, clearance_h: torch.Tensor, origin: tuple[float, float],
                 res: float, device: torch.device):
        self.support_h = support_h.to(device)
        self.clearance_h = clearance_h.to(device)
        self.origin = origin
        self.res = float(res)
        self.device = device
        self.plane = False

    @classmethod
    def from_model(cls, model: mujoco.MjModel, cfg, terrain_map, device: str | torch.device = "cpu"):
        dev = torch.device(device)
        if cfg.terrain.track_name == "flat":
            return PlaneSurface(dev)

        origins = terrain_map.origins_np
        res = float(cfg.terrain.field_resolution_m)
        half_w = 0.5 * cfg.terrain.tile_size[0] + cfg.terrain.field_half_margin_m
        half_l = 0.5 * cfg.terrain.tile_size[1] + cfg.terrain.field_half_margin_m
        centers = terrain_map.tile_centers_np
        x0 = float(centers[:, 0].min() - half_w)
        y0 = float(centers[:, 1].min() - half_l)
        x1 = float(centers[:, 0].max() + half_w)
        y1 = float(centers[:, 1].max() + half_l)

        digest = hashlib.sha256()
        digest.update(f"rc2027_v2|{cfg.terrain.track_name}|{origins.shape}|{x0:.3f},{y0:.3f},{x1:.3f},{y1:.3f}|{res}".encode())
        digest.update(model.geom_pos.tobytes())
        digest.update(model.geom_size.tobytes())
        digest.update(model.geom_group.tobytes())
        cache_path = Path(cfg.terrain.field_cache_dir) / f"surface_{digest.hexdigest()[:16]}.pt"
        if cache_path.exists():
            payload = torch.load(cache_path, map_location=dev, weights_only=True)
            return cls(payload["support_h"], payload["clearance_h"], (x0, y0), res, dev)

        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        # 临时将限高门横梁/纵梁geom_group标记为1，确保支撑层与限高净空层严格分离且不改变渲染组
        overhang_ids = [
            g for g in range(model.ngeom)
            if (name := model.geom(g).name) and ("crossbar" in name or "longbar" in name)
        ]
        saved_groups = model.geom_group[overhang_ids].copy() if overhang_ids else None
        if overhang_ids:
            model.geom_group[overhang_ids] = 1
        try:
            xs = np.arange(x0, x1 + 1e-9, res, dtype=np.float64)
            ys = np.arange(y0, y1 + 1e-9, res, dtype=np.float64)
            ny, nx = len(ys), len(xs)
            support = np.zeros((ny, nx), dtype=np.float32)
            clearance = np.ones((ny, nx), dtype=np.float32)

            group_support = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
            group_overhead = np.array([0, 1, 0, 0, 0, 0], dtype=np.uint8)
            dir_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            dir_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            gid = np.zeros(1, dtype=np.int32)
            pnt_top = np.zeros(3, dtype=np.float64)
            pnt_bot = np.array([0.0, 0.0, 0.02], dtype=np.float64)
            pnt_top[2] = 1.5

            for iy, y in enumerate(ys):
                pnt_top[1] = y
                pnt_bot[1] = y
                for ix, x in enumerate(xs):
                    pnt_top[0] = x
                    pnt_bot[0] = x
                    d_down = mujoco.mj_ray(model, data, pnt_top, dir_down, group_support, 1, -1, gid)
                    if d_down >= 0.0:
                        support[iy, ix] = float(np.clip(1.5 - d_down, -0.5, 1.5))
                    d_up = mujoco.mj_ray(model, data, pnt_bot, dir_up, group_overhead, 1, -1, gid)
                    if d_up >= 0.0:
                        clearance[iy, ix] = float(np.clip(0.02 + d_up, 0.05, 1.0))
        finally:
            if overhang_ids and saved_groups is not None:
                model.geom_group[overhang_ids] = saved_groups

        # 对0.02m薄限高横梁做小范围min膨胀，保证0.10m步长高度图不会漏扫横梁
        clr_t = torch.from_numpy(clearance)[None, None, :, :]
        clr_dilated = -F.max_pool2d(-clr_t, kernel_size=5, stride=1, padding=2)[0, 0]

        sup_t = torch.from_numpy(support)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"support_h": sup_t, "clearance_h": clr_dilated}, cache_path)
        return cls(sup_t, clr_dilated, (x0, y0), res, dev)

    def _sample(self, grid: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
        gx = (xy[..., 0] - self.origin[0]) / self.res
        gy = (xy[..., 1] - self.origin[1]) / self.res
        h, w = grid.shape
        gx = gx.clamp(0.0, w - 1.001)
        gy = gy.clamp(0.0, h - 1.001)
        x0 = gx.floor().long()
        y0 = gy.floor().long()
        fx, fy = gx - x0, gy - y0
        v00 = grid[y0, x0]
        v01 = grid[y0, x0 + 1]
        v10 = grid[y0 + 1, x0]
        v11 = grid[y0 + 1, x0 + 1]
        return (v00 * (1 - fx) + v01 * fx) * (1 - fy) + (v10 * (1 - fx) + v11 * fx) * fy

    def height(self, xy: torch.Tensor) -> torch.Tensor:
        return self._sample(self.support_h, xy)

    def clearance(self, xy: torch.Tensor) -> torch.Tensor:
        return self._sample(self.clearance_h, xy)


class RaceTrackMap:
    """管理单赛道与7条全赛道网格布局，并在GPU上向量化计算航点进度、横向偏离与终点判定。"""

    def __init__(self, cfg, device: str | torch.device = "cpu"):
        self.cfg = cfg
        self.device = torch.device(device)
        name = cfg.terrain.track_name
        self.plane = name == "flat"
        self.track_names = () if self.plane else (TRACK_NAMES if name == "all" else (name,))
        self.num_cols = max(1, len(self.track_names))
        self.is_balance_beam = torch.tensor(
            [t == "balance_beam" for t in self.track_names], dtype=torch.bool, device=self.device
        )
        self.is_stepping_stones = torch.tensor(
            [t == "stepping_stones" for t in self.track_names], dtype=torch.bool, device=self.device
        )
        self.is_gap_assembly = torch.tensor(
            [t == "gap_assembly" for t in self.track_names], dtype=torch.bool, device=self.device
        )
        self.is_high_wall = torch.tensor(
            [t == "high_wall" for t in self.track_names], dtype=torch.bool, device=self.device
        )
        self.is_tire_array = torch.tensor(
            [t == "tire_array" for t in self.track_names], dtype=torch.bool, device=self.device
        )
        self.is_clearance_frame = torch.tensor(
            [t == "clearance_frame" for t in self.track_names], dtype=torch.bool, device=self.device
        )
        self.is_brick_bark_pit = torch.tensor(
            [t == "brick_bark_pit" for t in self.track_names], dtype=torch.bool, device=self.device
        )
        self.size = cfg.terrain.tile_size
        self.origins_np = np.zeros((1, 1, 3), dtype=np.float64)
        self.tile_centers_np = np.zeros((1, 2), dtype=np.float64)

        if not self.plane:
            wps_list = []
            goal_r_list = []
            lane_w_list = []
            spawn_offsets = []
            for tname in self.track_names:
                sp = TRACK_SPECS[tname]
                # 均转换为相对env_origin的局部坐标（出生点在(0, 0)）
                sx, sy = sp.spawn_xy
                wps = [(wx - sx, wy - sy) for wx, wy in sp.waypoints_xy]
                wps_list.append(wps)
                goal_r_list.append(sp.goal_radius)
                lane_w_list.append(sp.lane_half_width)
                spawn_offsets.append(sp.spawn_xy)
            self.waypoints = torch.tensor(wps_list, dtype=torch.float32, device=self.device)  # (T, 3, 2)
            self.goal_radii = torch.tensor(goal_r_list, dtype=torch.float32, device=self.device)
            self.lane_half_widths = torch.tensor(lane_w_list, dtype=torch.float32, device=self.device)
            self.spawn_offsets_np = np.asarray(spawn_offsets, dtype=np.float64)
            seg_vecs = self.waypoints[:, 1:, :] - self.waypoints[:, :-1, :]  # (T, 2, 2)
            seg_lens = seg_vecs.norm(dim=-1).clamp_min(1e-6)  # (T, 2)
            self.seg_vecs = seg_vecs
            self.seg_lens = seg_lens
            self.seg_dirs = seg_vecs / seg_lens[..., None]
            self.cum_lens = torch.cat(
                (torch.zeros_like(seg_lens[:, :1]), torch.cumsum(seg_lens, dim=-1)), dim=-1
            )  # (T, 3)
            self.total_lengths = self.cum_lens[:, -1]

    def bind(self, terrain_origins: torch.Tensor) -> None:
        self.origins_np = terrain_origins.detach().cpu().numpy()
        if self.plane:
            self.tile_centers_np = self.origins_np[:, :, :2].reshape(-1, 2)
            return
        centers = self.origins_np[0, :, :2] - self.spawn_offsets_np
        self.tile_centers_np = centers

    def track_metrics(self, rel_xy: torch.Tensor, track_ids: torch.Tensor):
        """计算当前点相对赛道中心折线的累计进度(m)、垂距(m)、目标前瞻方向角(rad)及终点标志。"""
        if self.plane:
            zeros = torch.zeros(rel_xy.shape[0], dtype=torch.float32, device=self.device)
            false = torch.zeros(rel_xy.shape[0], dtype=torch.bool, device=self.device)
            return zeros, zeros, zeros, zeros, false, false

        tid = track_ids.long().clamp(0, self.num_cols - 1)
        wps = self.waypoints[tid]         # (B, 3, 2)
        dirs = self.seg_dirs[tid]         # (B, 2, 2)
        lens = self.seg_lens[tid]         # (B, 2)
        cum = self.cum_lens[tid]          # (B, 3)

        # 对折线的两段分别投影，取距离更近的那段作为当前所在航段
        p0 = wps[:, :-1, :]               # (B, 2, 2)
        rel_p = rel_xy[:, None, :] - p0   # (B, 2, 2)
        proj = (rel_p * dirs).sum(-1).clamp(min=0.0)
        proj_clamped = torch.minimum(proj, lens)
        closest = p0 + dirs * proj_clamped[..., None]
        dists = (rel_xy[:, None, :] - closest).norm(dim=-1)  # (B, 2)
        best_seg = dists.argmin(dim=-1)   # (B,)

        b_idx = torch.arange(rel_xy.shape[0], device=self.device)
        lane_dist = dists[b_idx, best_seg]
        progress = cum[b_idx, best_seg] + proj_clamped[b_idx, best_seg]
        total_len = self.total_lengths[tid]

        # 计算前方lookahead目标点方向
        lookahead_s = torch.minimum(progress + self.cfg.commands.lookahead_m, total_len)
        on_seg1 = lookahead_s <= cum[:, 1]
        seg1_t = torch.minimum(lookahead_s, lens[:, 0])
        seg2_t = torch.minimum((lookahead_s - cum[:, 1]).clamp_min(0.0), lens[:, 1])
        target_pt = torch.where(
            on_seg1[:, None],
            wps[:, 0, :] + dirs[:, 0, :] * seg1_t[:, None],
            wps[:, 1, :] + dirs[:, 1, :] * seg2_t[:, None],
        )
        vec_to_target = target_pt - rel_xy
        desired_yaw = torch.atan2(vec_to_target[:, 1], vec_to_target[:, 0])

        goal_dist = (rel_xy - wps[:, -1, :]).norm(dim=-1)
        goal_reached = goal_dist <= self.goal_radii[tid]
        out_of_lane = lane_dist > self.lane_half_widths[tid]
        return progress, lane_dist, desired_yaw, total_len - progress, goal_reached, out_of_lane
