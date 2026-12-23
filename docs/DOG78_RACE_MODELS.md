# 78dog × 27rc-dog-race SuperMimic 训练与推理说明（`v8` 泛化加固版）

本文档记录 **NHK-DOT/78dog**（原重 **`32.760 kg`**，非对称力矩硬限 **`31.7 / 34.4 / 9.0 N·m`**）在 **xyls999/27rc-dog-race** 原物件障碍赛道（含 **NHK-DOT/78dog** 最新 `165/70R13` **384 自由度弹性空心外胎**）上的 **`v8` 泛摩擦/地形抗噪加固模型**、关键工程发现与完整盲测对比。

---

## 一、`v8` 泛摩擦与地形随机化盲测总表（64 环境 × 30s，对比 `v7`）

测试脚本：[`tools/eval_dog78_dr_stress.py`](../tools/eval_dog78_dr_stress.py)。摩擦范围**同步作用于轮子与所有地面/障碍物碰撞体**；`terrain_hm_dr` 对策略高度图注入 `σ=2.5 cm` 高斯噪声 + `±3 cm` 常值偏置 + `10%` 丢点（奖励/终止使用真值地形）；`wide_fric_terrain_dr` = `μ∈[0.30,1.80]` + **2× 质心/编码器偏置** + 高度图扰动 + 每 3s `±0.25 m/s` 随机外力推扰。

| 赛道 | 模型版本 | 路径 | `nominal` | `low_fric` (`0.25–0.45`) | `high_fric` (`1.4–2.2`) | `terrain_hm_dr` | `wide_fric_terrain_dr` | 演示视频 |
|---|---|---|---:|---:|---:|---:|---:|---|
| `BalanceBeam` | `v7` → **`v8`** | `checkpoints/dog78_race/01_balance_beam_v8/model_525.pt` | `99.5%` → **100.0%** | `25.1%` → **83.6%** | `91.7%` → **100.0%** | `99.5%` → **100.0%** | `85.9%` → `71.1%` | [`01_BalanceBeam.mp4`](../videos/dog78_race/01_BalanceBeam.mp4) |
| `HighWall` | `v7` → **`v8`** | `checkpoints/dog78_race/02_high_wall_v8/model_600.pt` | `100.0%` → **100.0%** | `55.8%` → **99.6%** | `100.0%` → **100.0%** | `100.0%` → **100.0%** | `96.9%` → **94.8%** | [`02_HighWall.mp4`](../videos/dog78_race/02_HighWall.mp4) |
| `SteppingStones` | `v7` → **`v8`** | `checkpoints/dog78_race/03_stepping_stones_v8/model_525.pt` | `93.2%` → **94.0%** | `6.3%` → **63.2%** | `88.6%` → **95.5%** | `56.6%` → **89.6%** | `38.7%` → **45.5%** | [`03_SteppingStones.mp4`](../videos/dog78_race/03_SteppingStones.mp4) |
| `ClearanceFrame` | `v7` (保留) | `checkpoints/dog78_race/04_clearance_frame_v7/model_250.pt` | **100.0%** | **100.0%** | **100.0%** | **98.7%** | **99.2%** | [`04_ClearanceFrame.mp4`](../videos/dog78_race/04_ClearanceFrame.mp4) |
| `GapAssembly` | `v7` → **`v8`** | `checkpoints/dog78_race/05_gap_assembly_v8/model_700.pt` | `100.0%` → **100.0%** | `0.6%` → **33.8%** | `13.1%` → **100.0%** | `99.3%` → **100.0%** | `52.5%` → **64.2%** | [`05_GapAssembly.mp4`](../videos/dog78_race/05_GapAssembly.mp4) |
| `TireArray` | `v7` → **`v8`** | `checkpoints/dog78_race/06_tire_array_v8/model_500.pt` | `87.6%` → **100.0%** | `0.0%` → **89.9%** | `31.0%` → **96.2%** | `92.1%` → **99.3%** | `46.3%` → **69.0%** | [`06_TireArray.mp4`](../videos/dog78_race/06_TireArray.mp4) |
| `BrickBarkPit` | `v7` (保留) | `checkpoints/dog78_race/07_brick_bark_pit_v7/model_1000.pt` | **99.0%** | **88.2%** | **88.6%** | **100.0%** | **100.0%** | [`07_BrickBarkPit.mp4`](../videos/dog78_race/07_BrickBarkPit.mp4) |

> **关键均值跃升**：7 关 `low_fric (0.25–0.45)` 均值从 **`25.1%` → `79.8%` (+54.7%)**，`high_fric (1.40–2.20)` 从 **`73.4%` → `97.2%` (+23.8%)**，`terrain_hm_dr` 从 **`92.4%` → `98.2%` (+5.8%)**，`nominal` 从 **`96.9%` → `99.0%` (+2.1%)**，`wide_fric_terrain_dr` 从 **`74.2%` → `77.7%` (+3.5%)**。

---

## 二、SuperMimic 可微世界模型域随机化三大关键发现（踩坑实录）

1. **禁止在训练期向可微世界模型注入不可观测的离散速度推扰**：
   - `v8b` 初版在训练期启用 `±0.20 m/s` 随机速度跳变（每 4s），直接破坏世界模型的马尔可夫转移预测，`wm_loss` 飙升 4.5×（`0.046 → 0.210`），叠加过高 `actor_lr=1.6e-3` 导致 5 关全部退化。
   - **修复**：训练期保持 `push_interval_s=0.0`，推扰仅保留给离线 DR 盲测；微调学习率降至 `lr=1.5e-4, actor_lr_scale=1.5`（峰值 `2.25e-4`）。
2. **高度图抗噪必须严格做 Actor ↔ WorldModel/Critic 非对称隔离**：
   - `agents/supermimic/imagine.py` 在 24 步想象推演中默认把 `actor_heightmap(state)` 直接同时传入 `privileged_from_heightmap`（Critic）和 `model_input_from_heightmap`（WorldModel）。当给 `actor_heightmap` 加入 `5%` 归零丢点时，世界模型每帧看到“幻觉悬崖”，导致 `v8c` 的 `wm_loss` 飙到 `0.50–0.72`！
   - **修复**：在 [`reference_task.py`](../src/tasks/locomotion/dog78_race/mdp/reference_task.py) 的 `privileged_from_heightmap` 和 `model_input_from_heightmap` 中，训练期强制切换为 `clean_heightmap(state)`，仅 **Actor** 观测带噪声/偏置/丢点的高度图。修复后 `wm_loss` 立降 10×（`0.67 → 0.028–0.148`），`ep_len` 飙升至 `465–777`！
3. **MuJoCo Warp `geom_solref` 必须先 `expand_model_fields`**：
   - 否则 `sim.model.geom_solref` 是 stride-0 广播张量，逐环境赋值会被覆盖成单一值。[`transition_adapter.py`](../src/tasks/locomotion/dog78_race/rl/transition_adapter.py) 已显式调用 `expand_model_fields(["geom_solref"])`，实测 `TIRE_SOLREF_0: (0.0236, 0.0446)`。

---

## 三、`TireArray` 专精奖励与 384-DoF 弹性轮胎说明

- 在 [`reference_rewards.py`](../src/tasks/locomotion/dog78_race/mdp/reference_rewards.py) 中，仅针对 `is_tire` 加固了：
  - 中心线惩罚：`lane_dist² × 28.0 + 1.5·|lane_dist| + heading_err² × 14.0 + vy² × 4.0`
  - 非足部触碰惩罚（兼顾弹性胎翻沿余量）：`>15 N` 单次 `1.8×`、持续 `2.8×`
  - 重心与平衡奖励：`orientation × 3.0`、`base_height × 2.5`、额外角速度阻尼，并新增正奖励 `tire_balance_bonus`
- **保留多档轮胎模型按需选用**：
  - **`06_tire_array_v8/model_500.pt`**（默认，DR 全能王，碰障率较 `model_250.pt` 再减半）：`nominal 100.0%` (`col=0.018`)、`low_fric 89.9%` (`col=0.017`)、`high_fric 96.2%` (`col=0.072`)、`hm_dr 99.3%` (`col=0.019`)、`wide_dr 69.0%` (`col=0.068`)；在 **384-DoF 弹性轮胎 `1.5×`** 下 **`16.76 s` 通关**（`26.73 mm`, `max_gz=-0.843`）。
  - **`06_tire_array_v7/model_1400.pt`**（仓库保留）：软接触 `100.0%`；在 **384-DoF 弹性轮胎 `1.0×`** 下 **`8.34 s` 通关**（`32.75 mm`, `max_gz=-0.923`）。
- 另：`BalanceBeam` 在 `v7/v8` 下均保持全活帧 4 轮在桥（`±0.18 rad` 髋限位 + `32.760 kg` 原重），实测 `RR_hip_joint` 平均力矩约 `32.17 N·m`（高负载贴限位）。

---

## 四、常用命令

```bash
.venv/bin/python -B tools/verify_dog78_strict.py
.venv/bin/python -B tools/eval_dog78_all.py --device cuda:0 --num-envs 64 --seconds 40.0
.venv/bin/python -B tools/eval_dog78_dr_stress.py --device cuda:0 --num-envs 64 --seconds 30.0
MUJOCO_GL=egl .venv/bin/python -B tools/eval_elastic_384dof.py \
  --checkpoint checkpoints/dog78_race/06_tire_array_v8/model_500.pt \
  --stiffness 1.5 --damping 1.5 --seconds 25.0
```
