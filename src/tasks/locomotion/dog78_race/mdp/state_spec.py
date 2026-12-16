# Copyright (c) 2026-2027 zh
"""内容：定义dog78_race任务的状态张量切片、观测分段及SuperMimic算法契约。"""

from __future__ import annotations

from agents.supermimic.interfaces import AlgorithmSpec

JOINT_NAMES: tuple[str, ...] = (
    "FL_hip_joint",
    "FL_thigh_joint",
    "FL_calf_joint",
    "FL_wheel_joint",
    "FR_hip_joint",
    "FR_thigh_joint",
    "FR_calf_joint",
    "FR_wheel_joint",
    "RL_hip_joint",
    "RL_thigh_joint",
    "RL_calf_joint",
    "RL_wheel_joint",
    "RR_hip_joint",
    "RR_thigh_joint",
    "RR_calf_joint",
    "RR_wheel_joint",
)

LEG_JOINT_INDICES: tuple[int, ...] = (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14)
WHEEL_JOINT_INDICES: tuple[int, ...] = (3, 7, 11, 15)

BASE_POS = slice(0, 3)
BASE_QUAT = slice(3, 7)
LIN_WORLD = slice(7, 10)
ANG_WORLD = slice(10, 13)
LIN_BODY = slice(13, 16)
ANG_BODY = slice(16, 19)
GRAVITY = slice(19, 22)
JOINT_POS = slice(22, 38)
JOINT_VEL = slice(38, 54)
FEET_POS = slice(54, 66)
FOOT_FORCE = slice(66, 70)
BASE_FORCE = slice(70, 71)
FOOT_AIR = slice(71, 75)
FOOT_CONTACT = slice(75, 79)
LAST_AIR = slice(79, 83)
FIRST_CONTACT = slice(83, 87)
YAW = 87
CONTACT_ANY = 88
PHYSICAL_DIM = 89

LAST_ACTION = slice(0, 16)
COMMAND_TIMER = 16
HEADING_TARGET = 17
STANDING = 18
FORWARD = 19
COMMAND_OVERRIDE = 20
PREV_PROGRESS = 21
MEMORY_DIM = 22

CONTEXT_FRICTION = 0
CONTEXT_COM = slice(1, 4)
CONTEXT_ENCODER_BIAS = slice(4, 20)
CONTEXT_PHYSICS = slice(0, 20)
CONTEXT_ORIGIN = slice(20, 23)
CONTEXT_TRACK_ID = 23
CONTEXT_EXTEROCEPTIVE_MASK = 24
CONTEXT_SPEED = 25
CONTEXT_DIM = 26

COMMAND_DIM = 3
ACTION_DIM = 16
PROPRIO_TERM_DIMS: tuple[int, ...] = (3, 3, 3, 12, 16, 16)
PROPRIO_DIM = sum(PROPRIO_TERM_DIMS)  # 53
HEIGHTMAP_SINGLE_DIM = 187  # 17 * 11
HEIGHTMAP_DIM = HEIGHTMAP_SINGLE_DIM * 2  # 374 (支撑地形高度 + 顶部限高净空)
DELTA_DIM = 52
PHYSICAL_FEATURE_DIM = 42
PRIVILEGED_DIM = 457
MODEL_INPUT_DIM = 455

SPEC = AlgorithmSpec(
    state_dim=PHYSICAL_DIM,
    delta_dim=DELTA_DIM,
    action_dim=ACTION_DIM,
    observation_dim=PROPRIO_DIM,
    privileged_dim=PRIVILEGED_DIM,
    context_dim=CONTEXT_DIM,
    memory_dim=MEMORY_DIM,
    command_dim=COMMAND_DIM,
    semantic_id="dog78_rc2027_race_v1",
    heightmap_dim=HEIGHTMAP_DIM,
    history_length=10,
    model_id="supermimic_proof_teacher_v2",
)
