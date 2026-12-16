# Copyright (c) 2026-2027 zh
"""
内容：
    将原始78dog模型转换为正向+X的MjLab资产（dog78.xml与meshes）。
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import struct
import xml.etree.ElementTree as ET

import numpy as np


_SQRT_HALF = float(np.sqrt(0.5))
_Q_NEG90_Z = np.array([_SQRT_HALF, 0.0, 0.0, -_SQRT_HALF], dtype=np.float64)
_R_NEG90_Z = np.array(
    [[0.0, 1.0, 0.0],
     [-1.0, 0.0, 0.0],
     [0.0, 0.0, 1.0]],
    dtype=np.float64,
)

BODY_RENAME = {
    "机身": "base",
    "左前髋": "FL_hip",
    "左前大腿": "FL_thigh",
    "左前小腿": "FL_calf",
    "左前轮": "FL_wheel",
    "右前髋": "FR_hip",
    "右前大腿": "FR_thigh",
    "右前小腿": "FR_calf",
    "右前轮": "FR_wheel",
    "左后髋": "RL_hip",
    "左后大腿": "RL_thigh",
    "左后小腿": "RL_calf",
    "左后轮": "RL_wheel",
    "右后髋": "RR_hip",
    "右后大腿": "RR_thigh",
    "右后小腿": "RR_calf",
    "右后轮": "RR_wheel",
}

JOINT_RENAME = {
    "左前髋_joint": "FL_hip_joint",
    "左前大腿_joint": "FL_thigh_joint",
    "左前小腿_joint": "FL_calf_joint",
    "左前轮_joint": "FL_wheel_joint",
    "右前髋_joint": "FR_hip_joint",
    "右前大腿_joint": "FR_thigh_joint",
    "右前小腿_joint": "FR_calf_joint",
    "右前轮_joint": "FR_wheel_joint",
    "左后髋_joint": "RL_hip_joint",
    "左后大腿_joint": "RL_thigh_joint",
    "左后小腿_joint": "RL_calf_joint",
    "左后轮_joint": "RL_wheel_joint",
    "右后髋_joint": "RR_hip_joint",
    "右后大腿_joint": "RR_thigh_joint",
    "右后小腿_joint": "RR_calf_joint",
    "右后轮_joint": "RR_wheel_joint",
}

# 来自78dog/script/run_mujoco_demo.py的精确轮面中心Z偏移与轮半径/半宽
WHEEL_TREAD_CENTER_Z = {
    "FL_wheel": 0.057,
    "FR_wheel": -0.040,
    "RL_wheel": 0.040,
    "RR_wheel": -0.057,
}
WHEEL_RADIUS = 0.0704
WHEEL_HALF_WIDTH = 0.0085
WHEEL_BODY_TO_SITE = {
    "FL_wheel": "FL",
    "FR_wheel": "FR",
    "RL_wheel": "RL",
    "RR_wheel": "RR",
}

# 约束78dog真实步态与深蹲可达工作区，禁止大腿/小腿±360°风车反折与髋部210°水平外翻
JOINT_LIMIT_OVERRIDES = {
    "FL_hip_joint": (-0.18, 0.75),
    "FR_hip_joint": (-0.75, 0.18),
    "RL_hip_joint": (-0.18, 0.75),
    "RR_hip_joint": (-0.75, 0.18),
    "FL_thigh_joint": (-0.35, 2.15),
    "FR_thigh_joint": (-0.35, 2.15),
    "RL_thigh_joint": (-2.15, 0.35),
    "RR_thigh_joint": (-2.15, 0.35),
    "FL_calf_joint": (-3.10, -0.50),
    "FR_calf_joint": (-3.10, -0.50),
    "RL_calf_joint": (0.50, 3.10),
    "RR_calf_joint": (0.50, 3.10),
}


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], dtype=np.float64)


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _parse_vec(text: str, length: int) -> np.ndarray:
    arr = np.fromstring(text, sep=" ", dtype=np.float64)
    if arr.shape != (length,):
        raise ValueError(f"Expected {length} floats, got '{text}'")
    return arr


def _fmt_vec(arr: np.ndarray) -> str:
    return " ".join(f"{v:.7g}" for v in arr.tolist())


def _read_binary_stl_vertices(path: Path) -> np.ndarray:
    with path.open("rb") as f:
        header = f.read(80)
        if len(header) < 80:
            raise ValueError(f"Invalid STL file (too short): {path}")
        count = struct.unpack("<I", f.read(4))[0]
        raw = f.read(count * 50)
        if len(raw) != count * 50:
            raise ValueError(f"Truncated STL file: {path}")
    verts = np.frombuffer(raw, dtype=np.uint8).reshape(count, 50)[:, 12:48].copy().view(np.float32)
    return verts.reshape(-1, 3).astype(np.float64)


def _load_mesh_vertices(source_dir: Path, root: ET.Element) -> dict[str, np.ndarray]:
    mesh_verts: dict[str, np.ndarray] = {}
    for m in root.findall("./asset/mesh"):
        name = m.attrib["name"]
        rel = m.attrib["file"]
        scale = _parse_vec(m.attrib["scale"], 3) if "scale" in m.attrib else np.ones(3, dtype=np.float64)
        mesh_verts[name] = _read_binary_stl_vertices(source_dir / rel) * scale[None, :]
    return mesh_verts


def _body_local_bounds(
    visual_geoms: list[ET.Element], mesh_verts: dict[str, np.ndarray], *, rotate_neg90_z: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    pts = []
    for g in visual_geoms:
        v = mesh_verts[g.attrib["mesh"]]
        pos = _parse_vec(g.attrib["pos"], 3) if "pos" in g.attrib else np.zeros(3, dtype=np.float64)
        quat = _parse_vec(g.attrib["quat"], 4) if "quat" in g.attrib else np.array([1.0, 0.0, 0.0, 0.0])
        if rotate_neg90_z:
            pos = _R_NEG90_Z @ pos
            quat = _quat_mul(_Q_NEG90_Z, quat)
        rot = _quat_to_mat(quat)
        pts.append(v @ rot.T + pos[None, :])
    stacked = np.vstack(pts)
    mn = stacked.min(axis=0)
    mx = stacked.max(axis=0)
    return 0.5 * (mn + mx), 0.5 * (mx - mn)


def _visual_rgba(new_body_name: str) -> str:
    if new_body_name == "base":
        return "0.24 0.27 0.31 1"
    if new_body_name.endswith("_wheel"):
        return "0.14 0.15 0.17 1"
    if new_body_name.endswith("_calf"):
        return "0.35 0.39 0.45 1"
    return "0.58 0.62 0.68 1"


def _add_collision_primitives(out_body: ET.Element, new_name: str, ctr: np.ndarray, half: np.ndarray) -> None:
    if new_name == "base":
        ET.SubElement(
            out_body,
            "geom",
            {
                "name": "base_collision",
                "class": "collision",
                "type": "box",
                "pos": _fmt_vec(ctr),
                "size": _fmt_vec(half),
            },
        )
        ET.SubElement(out_body, "site", {"name": "imu", "pos": "0 0 0", "size": "0.01", "group": "5"})
        return
    if new_name.endswith("_wheel"):
        tread_z = WHEEL_TREAD_CENTER_Z[new_name]
        site_name = WHEEL_BODY_TO_SITE[new_name]
        ET.SubElement(
            out_body,
            "geom",
            {
                "name": f"{site_name}_foot_collision",
                "class": "collision",
                "type": "cylinder",
                "pos": f"0 0 {tread_z:.6g}",
                "size": f"{WHEEL_RADIUS:.6g} {WHEEL_HALF_WIDTH:.6g}",
                "friction": "1.0 0.005 0.0001",
                "priority": "1",
            },
        )
        ET.SubElement(
            out_body,
            "site",
            {
                "name": site_name,
                "pos": f"0 0 {tread_z:.6g}",
                "size": f"{WHEEL_RADIUS:.6g}",
                "group": "5",
            },
        )
        return
    if new_name.endswith("_hip"):
        # hip内部结构被大腿/机身包围，仅保留微小保护球以免影响关节活动
        return
    # 大腿与小腿保留真实CAD包裹盒，防止穿透赛道障碍物
    shrink = np.minimum(half, np.array([0.003, 0.005, 0.003], dtype=np.float64))
    ET.SubElement(
        out_body,
        "geom",
        {
            "name": f"{new_name}_collision",
            "class": "collision",
            "type": "box",
            "pos": _fmt_vec(ctr),
            "size": _fmt_vec(np.maximum(half - shrink, 0.01)),
        },
    )


def _convert_body(
    src_body: ET.Element, mesh_verts: dict[str, np.ndarray], *, is_root: bool = False
) -> ET.Element:
    old_name = src_body.attrib["name"]
    new_name = BODY_RENAME[old_name]
    out_body = ET.Element("body", {"name": new_name})

    if is_root:
        out_body.attrib["pos"] = "0 0 0.37612"
        out_body.attrib["quat"] = "1 0 0 0"
        ET.SubElement(out_body, "freejoint", {"name": "floating_base_joint"})
    else:
        pos = _parse_vec(src_body.attrib["pos"], 3)
        quat = _parse_vec(src_body.attrib["quat"], 4) if "quat" in src_body.attrib else np.array([1.0, 0.0, 0.0, 0.0])
        if src_body.attrib["name"] in ("左前髋", "右前髋", "左后髋", "右后髋"):
            pos = _R_NEG90_Z @ pos
            quat = _quat_mul(_Q_NEG90_Z, quat)
        out_body.attrib["pos"] = _fmt_vec(pos)
        out_body.attrib["quat"] = _fmt_vec(quat)

    src_inertial = src_body.find("inertial")
    if src_inertial is None:
        raise ValueError(f"Body {old_name} missing <inertial>")
    iner_pos = _parse_vec(src_inertial.attrib["pos"], 3)
    iner_quat = _parse_vec(src_inertial.attrib["quat"], 4)
    if is_root:
        iner_pos = _R_NEG90_Z @ iner_pos
        iner_quat = _quat_mul(_Q_NEG90_Z, iner_quat)
    ET.SubElement(
        out_body,
        "inertial",
        {
            "pos": _fmt_vec(iner_pos),
            "quat": _fmt_vec(iner_quat),
            "mass": src_inertial.attrib["mass"],
            "diaginertia": src_inertial.attrib["diaginertia"],
        },
    )

    if not is_root:
        src_joint = src_body.find("joint")
        if src_joint is None:
            raise ValueError(f"Body {old_name} missing <joint>")
        j_attr = dict(src_joint.attrib)
        j_attr["name"] = JOINT_RENAME[j_attr["name"]]
        if j_attr["name"] in JOINT_LIMIT_OVERRIDES:
            lo, hi = JOINT_LIMIT_OVERRIDES[j_attr["name"]]
            j_attr["range"] = f"{lo:.6g} {hi:.6g}"
            j_attr["limited"] = "true"
        elif "range" in j_attr:
            j_attr["limited"] = "true"
        ET.SubElement(out_body, "joint", j_attr)

    visual_geoms = [
        g for g in src_body.findall("geom")
        if g.attrib.get("contype") == "0" and g.attrib.get("conaffinity") == "0" and "mesh" in g.attrib
    ]
    if not visual_geoms:
        raise ValueError(f"Body {old_name} has no visual mesh geoms")

    rgba = _visual_rgba(new_name)
    for g in visual_geoms:
        g_pos = _parse_vec(g.attrib["pos"], 3) if "pos" in g.attrib else np.zeros(3, dtype=np.float64)
        g_quat = _parse_vec(g.attrib["quat"], 4) if "quat" in g.attrib else np.array([1.0, 0.0, 0.0, 0.0])
        if is_root:
            g_pos = _R_NEG90_Z @ g_pos
            g_quat = _quat_mul(_Q_NEG90_Z, g_quat)
        ET.SubElement(
            out_body,
            "geom",
            {
                "class": "visual",
                "type": "mesh",
                "mesh": g.attrib["mesh"],
                "pos": _fmt_vec(g_pos),
                "quat": _fmt_vec(g_quat),
                "rgba": rgba,
            },
        )

    ctr, half = _body_local_bounds(visual_geoms, mesh_verts, rotate_neg90_z=is_root)
    _add_collision_primitives(out_body, new_name, ctr, half)

    for child in src_body.findall("body"):
        out_body.append(_convert_body(child, mesh_verts, is_root=False))
    return out_body


def build_dog78_asset(source_dir: Path, target_dir: Path) -> Path:
    src_xml = source_dir / "scene.xml"
    if not src_xml.exists():
        raise FileNotFoundError(f"Missing source 78dog scene.xml: {src_xml}")

    src_root = ET.parse(src_xml).getroot()
    mesh_verts = _load_mesh_vertices(source_dir, src_root)

    xml_dir = target_dir / "xmls"
    meshes_dir = xml_dir / "meshes"
    meshes_dir.mkdir(parents=True, exist_ok=True)

    out_root = ET.Element("mujoco", {"model": "dog78"})
    ET.SubElement(out_root, "compiler", {"angle": "radian", "meshdir": "meshes"})

    default_root = ET.SubElement(out_root, "default")
    dog_default = ET.SubElement(default_root, "default", {"class": "robot"})
    ET.SubElement(dog_default, "geom", {"friction": "0.6 0.005 0.0001"})
    vis_default = ET.SubElement(dog_default, "default", {"class": "visual"})
    ET.SubElement(vis_default, "geom", {"contype": "0", "conaffinity": "0", "group": "2"})
    col_default = ET.SubElement(dog_default, "default", {"class": "collision"})
    ET.SubElement(col_default, "geom", {"group": "3", "condim": "3", "contype": "1", "conaffinity": "1"})

    asset = ET.SubElement(out_root, "asset")
    copied = set()
    for m in src_root.findall("./asset/mesh"):
        rel = m.attrib["file"]
        src_mesh = source_dir / rel
        dst_mesh = meshes_dir / src_mesh.name
        if src_mesh.name not in copied:
            shutil.copy2(src_mesh, dst_mesh)
            copied.add(src_mesh.name)
        m_attr = {"name": m.attrib["name"], "file": src_mesh.name}
        if "scale" in m.attrib:
            m_attr["scale"] = m.attrib["scale"]
        ET.SubElement(asset, "mesh", m_attr)

    src_base = src_root.find("./worldbody/body[@name='机身']")
    if src_base is None:
        raise ValueError("Missing root body '机身' in source XML")

    worldbody = ET.SubElement(out_root, "worldbody")
    worldbody.append(_convert_body(src_base, mesh_verts, is_root=True))

    contact = ET.SubElement(out_root, "contact")
    for leg in ("FL", "FR", "RL", "RR"):
        ET.SubElement(contact, "exclude", {"body1": "base", "body2": f"{leg}_thigh"})
        ET.SubElement(contact, "exclude", {"body1": f"{leg}_hip", "body2": f"{leg}_calf"})
        ET.SubElement(contact, "exclude", {"body1": f"{leg}_thigh", "body2": f"{leg}_wheel"})

    sensor = ET.SubElement(out_root, "sensor")
    ET.SubElement(sensor, "gyro", {"name": "imu_ang_vel", "site": "imu"})
    ET.SubElement(sensor, "velocimeter", {"name": "imu_lin_vel", "site": "imu"})
    ET.SubElement(sensor, "accelerometer", {"name": "imu_lin_acc", "site": "imu"})
    ET.SubElement(
        sensor,
        "framezaxis",
        {"name": "imu_upvector", "objtype": "body", "objname": "world", "reftype": "site", "refname": "imu"},
    )
    ET.SubElement(sensor, "subtreeangmom", {"name": "root_angmom", "body": "base"})

    tree = ET.ElementTree(out_root)
    ET.indent(tree, space="  ")
    out_xml = xml_dir / "dog78.xml"
    tree.write(out_xml, encoding="utf-8", xml_declaration=True)
    print(f"Built dog78 asset at {out_xml} ({len(copied)} STL meshes)")
    return out_xml


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    default_source = repo_root.parent / "78dog" / "model"
    default_target = repo_root / "src" / "assets" / "robots" / "dog78"

    parser = argparse.ArgumentParser(description="Build positive-X dog78 MJCF asset from 78dog model.")
    parser.add_argument("--source-dir", type=Path, default=default_source)
    parser.add_argument("--target-dir", type=Path, default=default_target)
    args = parser.parse_args()
    build_dog78_asset(args.source_dir.resolve(), args.target_dir.resolve())


if __name__ == "__main__":
    main()
