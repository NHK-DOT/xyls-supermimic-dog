# Copyright (c) 2026-2027 zh
"""
内容：
    从27rc-dog-race原始赛道XML按原物件切分7条独立分赛道（排除绕桩slalom），
    提供MjLab SubTerrainCfg及每条赛道的起点、路径航点、完成终点与赛道边界定义。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
from mjlab.terrains.terrain_generator import SubTerrainCfg, TerrainGeometry, TerrainOutput
import numpy as np


RC2027_COURSE_XML: Path = Path(__file__).resolve().parent / "xmls" / "obstacle_course_2027.xml"

TRACK_NAMES: tuple[str, ...] = (
    "balance_beam",
    "high_wall",
    "stepping_stones",
    "clearance_frame",
    "gap_assembly",
    "tire_array",
    "brick_bark_pit",
)

TILE_SIZE: tuple[float, float] = (7.0, 5.0)
FLOOR_HALF_HEIGHT: float = 0.05


@dataclass(frozen=True)
class TrackSpec:
    """单条切片赛道的原物件对齐变换、起点、路径航点、终点与车道半宽（均相对子地形中心）。"""

    name: str
    # 将原obstacle_course_2027中的body世界坐标平移旋转到子地形中心(0,0,0)：p_tile = R_z(yaw_deg) @ p_world + translate_xy
    # 注：先围绕pivot_world对齐到原点，再旋转yaw_deg，最后平移到pivot_tile。
    pivot_world: tuple[float, float, float]
    yaw_deg: float
    pivot_tile: tuple[float, float, float]
    spawn_xy: tuple[float, float]
    spawn_z_offset: float
    waypoints_xy: tuple[tuple[float, float], ...]
    goal_radius: float
    lane_half_width: float


TRACK_SPECS: dict[str, TrackSpec] = {
    "balance_beam": TrackSpec(
        name="balance_beam",
        pivot_world=(-2.0, 1.55, 0.0),
        yaw_deg=0.0,
        pivot_tile=(0.0, 0.0, 0.0),
        spawn_xy=(-2.15, 0.0),
        spawn_z_offset=0.0,
        waypoints_xy=((-2.15, 0.0), (0.0, 0.0), (2.15, 0.0)),
        goal_radius=0.35,
        lane_half_width=0.22,
    ),
    "high_wall": TrackSpec(
        name="high_wall",
        pivot_world=(0.95, 1.55, 0.0),
        yaw_deg=0.0,
        pivot_tile=(0.0, 0.0, 0.0),
        spawn_xy=(-1.15, 0.0),
        spawn_z_offset=0.0,
        waypoints_xy=((-1.15, 0.0), (0.0, 0.0), (1.45, 0.0)),
        goal_radius=0.30,
        lane_half_width=0.22,
    ),
    "stepping_stones": TrackSpec(
        name="stepping_stones",
        pivot_world=(4.04, 1.55, 0.0),
        yaw_deg=0.0,
        pivot_tile=(0.0, 0.0, 0.0),
        spawn_xy=(-2.35, 0.0),
        spawn_z_offset=0.0,
        waypoints_xy=((-2.35, 0.0), (0.0, 0.0), (2.35, 0.0)),
        goal_radius=0.35,
        lane_half_width=0.30,
    ),
    "clearance_frame": TrackSpec(
        name="clearance_frame",
        pivot_world=(1.37, -1.88, 0.0),
        yaw_deg=0.0,
        pivot_tile=(0.0, 0.0, 0.0),
        spawn_xy=(-1.15, 0.0),
        spawn_z_offset=0.0,
        waypoints_xy=((-1.15, 0.0), (0.0, 0.0), (1.35, 0.0)),
        goal_radius=0.30,
        lane_half_width=0.28,
    ),
    "gap_assembly": TrackSpec(
        name="gap_assembly",
        pivot_world=(-5.95, -1.90, 0.0),
        yaw_deg=90.0,
        pivot_tile=(-0.40, -0.70, 0.0),
        spawn_xy=(-2.30, -0.70),
        spawn_z_offset=0.0,
        waypoints_xy=((-2.30, -0.70), (-0.40, -0.70), (-0.40, 2.05)),
        goal_radius=0.45,
        lane_half_width=0.24,
    ),
    "tire_array": TrackSpec(
        name="tire_array",
        pivot_world=(-1.35, -1.75, 0.0),
        yaw_deg=0.0,
        pivot_tile=(0.0, 0.0, 0.0),
        spawn_xy=(-1.75, 0.0),
        spawn_z_offset=0.0,
        waypoints_xy=((-1.75, 0.0), (0.0, 0.0), (1.75, 0.0)),
        goal_radius=0.35,
        lane_half_width=0.18,
    ),
    "brick_bark_pit": TrackSpec(
        name="brick_bark_pit",
        pivot_world=(-6.35, 0.35, 0.0),
        yaw_deg=-90.0,
        pivot_tile=(-0.75, 1.00, 0.0),
        spawn_xy=(-1.40, 0.50),
        spawn_z_offset=0.0,
        waypoints_xy=((-1.40, 0.50), (0.75, 0.50), (0.75, -1.65)),
        goal_radius=0.45,
        lane_half_width=0.30,
    ),
}


def _parse_floats(text: str) -> np.ndarray:
    return np.fromstring(text, sep=" ", dtype=np.float64)


def _euler_deg_to_quat(euler_deg: np.ndarray) -> np.ndarray:
    """将MuJoCo默认XYZ外旋欧拉角（角度制）转换为四元数(w, x, y, z)。"""
    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_euler2Quat(quat, np.deg2rad(euler_deg), "xyz")
    return quat


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    out = np.zeros(4, dtype=np.float64)
    mujoco.mju_mulQuat(out, q1, q2)
    return out


def _quat_rot_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    out = np.zeros(3, dtype=np.float64)
    mujoco.mju_rotVecQuat(out, v, q)
    return out


def _zaxis_to_quat(direction: np.ndarray) -> np.ndarray:
    """将单位z轴旋转对齐到给定方向向量的四元数(w, x, y, z)。"""
    norm = float(np.linalg.norm(direction))
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    u = direction / norm
    z = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    dot = float(np.dot(z, u))
    if dot > 1.0 - 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    if dot < -1.0 + 1e-12:
        return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    q = np.array([1.0 + dot, u[1] * -1.0, u[0] * 1.0, 0.0], dtype=np.float64)
    # 叉乘 z x u = (-u_y, u_x, 0)
    return q / np.linalg.norm(q)


def _elem_local_pose(elem: ET.Element) -> tuple[np.ndarray, np.ndarray]:
    pos = _parse_floats(elem.attrib["pos"]) if "pos" in elem.attrib else np.zeros(3, dtype=np.float64)
    if "quat" in elem.attrib:
        quat = _parse_floats(elem.attrib["quat"])
    elif "euler" in elem.attrib:
        quat = _euler_deg_to_quat(_parse_floats(elem.attrib["euler"]))
    else:
        quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return pos, quat


@lru_cache(maxsize=1)
def _load_course_templates() -> tuple[dict[str, np.ndarray], dict[str, tuple[dict, ...]]]:
    """解析原始course XML，提取网格顶点并将各障碍body树展平为世界空间geom模板。"""
    if not RC2027_COURSE_XML.exists():
        raise FileNotFoundError(f"Missing course XML: {RC2027_COURSE_XML}")
    root = ET.parse(RC2027_COURSE_XML).getroot()
    meshes: dict[str, np.ndarray] = {}
    for m in root.findall("./asset/mesh"):
        meshes[m.attrib["name"]] = _parse_floats(m.attrib["vertex"])

    templates: dict[str, tuple[dict, ...]] = {}
    worldbody = root.find("worldbody")
    if worldbody is None:
        raise ValueError("Course XML missing <worldbody>")

    def _collect(body: ET.Element, parent_pos: np.ndarray, parent_quat: np.ndarray, bucket: list[dict]) -> None:
        b_pos, b_quat = _elem_local_pose(body)
        w_pos = parent_pos + _quat_rot_vec(parent_quat, b_pos)
        w_quat = _quat_mul(parent_quat, b_quat)
        for g in body.findall("geom"):
            size = tuple(float(x) for x in _parse_floats(g.attrib["size"])) if "size" in g.attrib else None
            if "fromto" in g.attrib:
                pts = _parse_floats(g.attrib["fromto"]).reshape(2, 3)
                g_pos_local = 0.5 * (pts[0] + pts[1])
                diff = pts[1] - pts[0]
                g_quat_local = _zaxis_to_quat(diff)
                half_len = 0.5 * float(np.linalg.norm(diff))
                radius = size[0] if size is not None else 0.004
                size = (radius, half_len)
            else:
                g_pos_local, g_quat_local = _elem_local_pose(g)
            g_pos = w_pos + _quat_rot_vec(w_quat, g_pos_local)
            g_quat = _quat_mul(w_quat, g_quat_local)
            rgba = tuple(float(x) for x in _parse_floats(g.attrib["rgba"])) if "rgba" in g.attrib else (0.7, 0.7, 0.7, 1.0)
            contype = int(g.attrib["contype"]) if "contype" in g.attrib else 1
            conaffinity = int(g.attrib["conaffinity"]) if "conaffinity" in g.attrib else 1
            group = int(g.attrib["group"]) if "group" in g.attrib else 0
            bucket.append({
                "name": g.attrib["name"],
                "type": g.attrib["type"] if "type" in g.attrib else "sphere",
                "pos": g_pos,
                "quat": g_quat,
                "size": size,
                "mesh": g.attrib["mesh"] if "mesh" in g.attrib else None,
                "rgba": rgba,
                "contype": contype,
                "conaffinity": conaffinity,
                "group": group,
            })
        for child in body.findall("body"):
            _collect(child, w_pos, w_quat, bucket)

    identity_pos = np.zeros(3, dtype=np.float64)
    identity_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    for top in worldbody.findall("body"):
        name = top.attrib["name"]
        if name == "slalom":
            continue
        if name not in TRACK_SPECS:
            continue
        geoms: list[dict] = []
        _collect(top, identity_pos, identity_quat, geoms)
        templates[name] = tuple(geoms)

    missing = set(TRACK_NAMES) - set(templates)
    if missing:
        raise ValueError(f"Missing obstacle bodies in {RC2027_COURSE_XML}: {sorted(missing)}")
    return meshes, templates


def _ensure_meshes(spec: mujoco.MjSpec, meshes: dict[str, np.ndarray]) -> None:
    existing = {m.name for m in spec.meshes}
    for name, verts in meshes.items():
        if name not in existing:
            spec.add_mesh(name=name, uservert=verts.tolist())


def _geom_type_enum(kind: str) -> mujoco.mjtGeom:
    mapping = {
        "box": mujoco.mjtGeom.mjGEOM_BOX,
        "mesh": mujoco.mjtGeom.mjGEOM_MESH,
        "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
        "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
        "capsule": mujoco.mjtGeom.mjGEOM_CAPSULE,
    }
    return mapping[kind]


@dataclass
class Rc2027SubTerrainCfg(SubTerrainCfg):
    """按原物件生成27rc-dog-race单个切片障碍赛道，并放置连续平整地坪。"""

    track_name: str = "high_wall"
    size: tuple[float, float] = TILE_SIZE
    uid_prefix: str = ""

    def function(
        self, difficulty: float, spec: mujoco.MjSpec, rng: np.random.Generator
    ) -> TerrainOutput:
        del difficulty, rng
        if self.track_name not in TRACK_SPECS:
            raise ValueError(f"Unknown rc2027 track: {self.track_name}")

        track = TRACK_SPECS[self.track_name]
        meshes, templates = _load_course_templates()
        _ensure_meshes(spec, meshes)

        body = spec.body("terrain")
        if body is None:
            raise RuntimeError("TerrainGenerator must create 'terrain' body before calling function")

        cx = 0.5 * self.size[0]
        cy = 0.5 * self.size[1]
        prefix = f"{self.uid_prefix}_{self.track_name}" if self.uid_prefix else self.track_name
        existing_names = {g.name for g in body.geoms}
        suffix_idx = 0
        while f"{prefix}_{suffix_idx}_floor" in existing_names:
            suffix_idx += 1
        tag = f"{prefix}_{suffix_idx}"

        geometries: list[TerrainGeometry] = []
        floor = body.add_geom(
            name=f"{tag}_floor",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[cx, cy, -FLOOR_HALF_HEIGHT],
            size=[0.5 * self.size[0], 0.5 * self.size[1], FLOOR_HALF_HEIGHT],
            rgba=[0.90, 0.90, 0.90, 1.0],
            friction=[1.0, 0.005, 0.0001],
            contype=1,
            conaffinity=1,
        )
        geometries.append(TerrainGeometry(geom=floor))

        pivot_w = np.array(track.pivot_world, dtype=np.float64)
        pivot_t = np.array([cx + track.pivot_tile[0], cy + track.pivot_tile[1], track.pivot_tile[2]], dtype=np.float64)
        yaw_q = _euler_deg_to_quat(np.array([0.0, 0.0, track.yaw_deg], dtype=np.float64))

        for item in templates[self.track_name]:
            rel_p = item["pos"] - pivot_w
            tile_p = pivot_t + _quat_rot_vec(yaw_q, rel_p)
            tile_q = _quat_mul(yaw_q, item["quat"])
            kwargs = {
                "name": f"{tag}_{item['name']}",
                "type": _geom_type_enum(item["type"]),
                "pos": tile_p.tolist(),
                "quat": tile_q.tolist(),
                "rgba": list(item["rgba"]),
                "friction": [0.8, 0.003, 0.0001] if self.track_name == "tire_array" else [0.9, 0.005, 0.0001],
                "contype": item["contype"],
                "conaffinity": item["conaffinity"],
                "group": item["group"],
            }
            if self.track_name == "tire_array" and item["contype"] != 0:
                # 等效165/70R13平放空外胎柔顺接触（参考NHK-DOT/78dog docs/TIRE_165.md: ~10.58 N/mm, 39mm@400N）
                kwargs["solref"] = [0.032, 0.85]
                kwargs["solimp"] = [0.45, 0.92, 0.04, 0.5, 2.0]
                kwargs["priority"] = 2
            if item["type"] == "mesh":
                kwargs["meshname"] = item["mesh"]
            elif item["size"] is not None:
                kwargs["size"] = list(item["size"])
            geom = body.add_geom(**kwargs)
            geometries.append(TerrainGeometry(geom=geom))

        origin = np.array([cx + track.spawn_xy[0], cy + track.spawn_xy[1], track.spawn_z_offset], dtype=np.float64)
        return TerrainOutput(origin=origin, geometries=geometries)
