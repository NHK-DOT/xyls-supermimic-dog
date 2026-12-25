# 78dog × 27rc-dog-race SuperMimic 训练与推理说明（`v8` 泛化加固版）

本文档记录 **NHK-DOT/78dog**（原重 **`32.760 kg`**，非对称力矩硬限 **`31.7 / 34.4 / 9.0 N·m`**）在 **xyls999/27rc-dog-race** 原物件障碍赛道（含 **NHK-DOT/78dog** 最新 `165/70R13` **384 自由度弹性空心外胎**）上的 **`v8` 泛摩擦/地形抗噪加固模型**、关键工程发现与完整盲测对比。

---

## 一、`v8` 泛摩擦与地形随机化盲测总表（64 环境 × 30s，对比 `v7`）

测试脚本：[`tools/eval_dog78_dr_stress.py`](../tools/eval_dog78_dr_stress.py)。摩擦范围**同步作用于轮子与所有地面/障碍物碰撞体**；`terrain_hm_dr` 对策略高度图注入 `σ=2.5 cm` 高斯噪声 + `±3 cm` 常值偏置 + `10%` 丢点（奖励/终止使用真值地形）；`wide_fric_terrain_dr` = `μ∈[0.30,1.80]` + **2× 质心/编码器偏置** + 高度图扰动 + 每 3s `±0.25 m/s` 随机外力推扰。

| 赛道 | 模型版本 | 路径 | `nominal` | `low_fric` (`0.25–0.45`) | `high_fric` (`1.4–2.2`) | `terrain_hm_dr` | `wide_fric_terrain_dr` | 演示视频 |
|---|---|---|---:|---:|---:|---:|---:|---|
| `BalanceBeam` | `v7` → **`v8`** | `checkpoints/dog78_race/01_balance_beam_v8/model_525.pt` | `99.5%` → **100.0%** | `25.1%` → **83.6%** | `91.7%` → **100.0%** | `99.5%` → **100.0%** | `85.9%` → `71.1%` | [`01_BalanceBeam.mp4`](../videos/dog78_race/01_BalanceBeam.mp4) |
| `HighWall` | `v8` → **`v10`** | `checkpoints/dog78_race/02_high_wall_v10/model_900.pt` | **100.0%** (`col 0.003`, `tilt 6.10°`) | **99.6%** (`99.6%`) | **100.0%** (`100.0%`) | **100.0%** (`100.0%`) | **95.3%** (`94.8%`) | [`02_HighWall.mp4`](../videos/dog78_race/02_HighWall.mp4) |
| `SteppingStones` | `v8` → **`v10`** | `checkpoints/dog78_race/03_stepping_stones_v10/model_600.pt` | `89.6%` → **100.0%** (`col 0.003`) | `63.2%` → **89.6%** | `95.5%` → **96.9%** | `89.6%` → **100.0%** | `45.5%` → `42.1%` | [`03_SteppingStones.mp4`](../videos/dog78_race/03_SteppingStones.mp4) |
| `ClearanceFrame` | `v7` (保留) | `checkpoints/dog78_race/04_clearance_frame_v7/model_250.pt` | **100.0%** | **100.0%** | **100.0%** | **98.7%** | **99.2%** | [`04_ClearanceFrame.mp4`](../videos/dog78_race/04_ClearanceFrame.mp4) |
| `GapAssembly` | `v7` → **`v8`** | `checkpoints/dog78_race/05_gap_assembly_v8/model_700.pt` | `100.0%` → **100.0%** | `0.6%` → **33.8%** | `13.1%` → **100.0%** | `99.3%` → **100.0%** | `52.5%` → **64.2%** | [`05_GapAssembly.mp4`](../videos/dog78_race/05_GapAssembly.mp4) |
| `TireArray` | `v8` → **`v9`** (`0.13 m` 严中线) | `checkpoints/dog78_race/06_tire_array_v9/model_300.pt` | `82.4%` → **97.0%** | `47.0%` → **65.9%** | `56.6%` → **76.6%** | `62.7%` → **96.2%** | `34.0%` → **51.5%** | [`06_TireArray.mp4`](../videos/dog78_race/06_TireArray.mp4) |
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
- **`06_tire_array_v9/model_300.pt`（方案 A 默认推荐，彻底解决“骑肚卡死”+ 严中线稳重心）**：
  - 根因定位：两排空心 `165/70R13` 轮胎中心在 `y = ±0.275 m`（孔洞 `±[0.109, 0.441] m`），与 `dog78` 站立轮距 `±0.23 m` 重合；`v9b_600` 强压 `lane_half_width=0.10 m` + 双轮对称约束导致四轮落孔、底盘骑肚卡死。
  - 修复（严格限定于 `is_tire`）：`lane_half_width=0.13 m`、`tire_yaw_fail=0.26 rad`、用 `tire_smooth_sup ∈ [0.14, 0.165] m` 消除空洞 `support_z` 跳变、目标底盘高度抬至 `eff_sup + 0.38 m` + `base_z < 0.42 m` 防骑肚重罚、`leg_lift=1.15`、平滑中线墙屏障 `0.075→0.130 m` + 停滞重罚 `+2.0`，从 `v8_500` 热启动训练 `300` 轮。
  - **全 384-DoF 弹性轮胎 3/3 全刚度直通终点**：
    - `1.0×`：`reached_goal=True`、`10.66 s`、`mean_lane=0.036 m`、`max_lane=0.137 m`、`mean_tilt=6.60°`、`max_tilt=17.96°`、`com_z_std=54.3 mm`（`v8_500` 在 `1.0×` 下 `5.36 s` 侧翻失败）
    - `1.5×`：`reached_goal=True`、`14.96 s`、`mean_lane=0.076 m`（vs `v8_500` `0.274 m`，**-72%**）、`max_lane=0.248 m`（vs `0.446 m`，**-44%**）、`mean_tilt=7.13°`（vs `14.57°`，**-51%**）、`max_tilt=20.81°`（vs `32.54°`，**-36%**）、`com_z_std=50.3 mm`（vs `65.8 mm`，**-24%**）
    - `0.75×`：`reached_goal=True`、`10.78 s`、`mean_lane=0.043 m`、`max_lane=0.161 m`、`mean_tilt=7.93°`、`max_tilt=21.88°`、`com_z_std=53.9 mm`
  - **保留旧版按需选用**：[`06_tire_array_v8/model_500.pt`](../checkpoints/dog78_race/06_tire_array_v8/)（`0.18 m` 宽松车道下 DR 全能）与 [`06_tire_array_v7/model_1400.pt`](../checkpoints/dog78_race/06_tire_array_v7/)。
- 另：`BalanceBeam` 在 `v7/v8` 下均保持全活帧 4 轮在桥（`±0.18 rad` 髋限位 + `32.760 kg` 原重），实测 `RR_hip_joint` 平均力矩约 `32.17 N·m`（高负载贴限位）。

---

## 五、`v10` 动作精调总结（按实测择优留用）

- **`HighWall v10/model_900.pt`（已晋升）**：取消前后分腿抬腿reward（`leg_lift=0`），改为双前轮/双后轮同高落顶 + 四足同步起跳冲量 + 柔和落地 + `foot_bump_scale=0.85`。实测 `100.0% (516/516)`、`col_frac` `0.008→0.003 (-63%)`、`mean_tilt` `9.91°→6.10° (-38%)`、`foot_spike` `33.1→29.6 N (-11%)`、`com_z_std` `68.7→61.2 mm`、`wide_fric_terrain_dr` `95.3%`。
- **`SteppingStones v10/model_600.pt`（已晋升）**：速度降 20%（`0.28→0.22 m/s`）、新增动态四周 `±5.5 cm` 桩心探测奖励、`leg_lift=1.45`、加重倾角/角速度/垂直速度稳态惩罚。实测 `nominal` `89.6%→100.0% (64/64)`、`low_fric` `63.2%→89.6% (+26.4%)`、`high_fric` `95.5%→96.9%`、`terrain_hm_dr` `89.6%→100.0% (+10.4%)`、`col_frac` `0.016→0.003 (-81%)`、`mean_tilt` `4.16°→3.07° (-26%)`。
- **`GapAssembly`（保留 `v8/model_700.pt`）**：同口径 `nominal` 下 `v8`（`100%`, `tilt=3.53°`, `leg_jerk=0.233`, `spike=28.3 N`）比 `v10`（`3.89–4.11°`, `leg_jerk=0.243–0.251`, `spike=28.9–30.2 N`）更顺稳。
- **`TireArray`（保留 `v9/model_300.pt`）**：`v10_ta/model_300.pt`（软锁轮 `wheel_speed=-0.80` + 高抬脚 `1.65`）在软接触达 `100.0% (128/128, col=0.012, tilt=5.01°, wheel_spd=4.24)`，但在真实 384-DoF 弹性轮胎上因软锁轮削弱翻胎壁推进而未能到终点；默认保留 `v9/model_300.pt`（`0.75×/1.0×/1.5×` 全通）。
- **`BrickBarkPit`（保留 `v7/model_1000.pt`）**：`v10_bbp` 过坑显著偏慢（30s 仅完成 `7–37` 趟），保留 `v7`（`98/98 = 100.0%`）。

## 四、常用命令

```bash
.venv/bin/python -B tools/verify_dog78_strict.py
.venv/bin/python -B tools/eval_dog78_all.py --device cuda:0 --num-envs 64 --seconds 40.0
.venv/bin/python -B tools/eval_dog78_dr_stress.py --device cuda:0 --num-envs 64 --seconds 30.0
MUJOCO_GL=egl .venv/bin/python -B tools/eval_elastic_384dof.py \
  --checkpoint checkpoints/dog78_race/06_tire_array_v9/model_300.pt \
  --stiffness 1.0 --damping 1.0 --seconds 25.0
```
