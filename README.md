# xyls-supermimic-dog (`78dog` × `27rc-dog-race` × SuperMimic)

简体中文 | [78dog 详细技术手册](docs/DOG78_RACE_MODELS.md) | [原上游仓库中文文档](README_zh.md)

基于 **SuperMimic**（可微世界模型 + 策略优化）与 **MjLab / MuJoCo Warp**，将 **16 自由度四足轮腿机器人 `78dog`**（原重 **`32.760 kg`**，力矩硬限 **`31.7 / 34.4 / 9.0 N·m`**）适配至 **ROBOCON 2027 原物件全障碍切片赛道（`27rc-dog-race`）**，含 **NHK-DOT/78dog** 最新 `165/70R13` **384 自由度弹性空心外胎**。

本仓库内置：
- **8 个实训验证的最佳模型权重**（`checkpoints/dog78_race/`：`v8` 泛化加固 5 关 + 已稳如泰山的 `v7` 3 关，均附 `task_config.json`）
- **7 条原物件赛道实录跟拍视频**（`videos/dog78_race/`：全部经逐帧画面核验）
- **全套训练代码、泛摩擦/地形随机化压力测试工具 (`tools/eval_dog78_dr_stress.py`) 与 384-DoF 弹性胎验证脚本 (`tools/eval_elastic_384dof.py`)**

---

## 一、`v8` 泛摩擦与地形随机化加固成绩总览（64 环境 × 30s，对比 `v7`）

> **`v8` 核心升级**：针对 5 个对极端摩擦/感知噪声敏感的赛道（`BalanceBeam`、`HighWall`、`SteppingStones`、`GapAssembly`、`TireArray`），引入：① **配对泛摩擦 `μ ∈ [0.25, 1.80]`**（每环境同步随机化轮子与所有地面/障碍物碰撞体）；② **非对称感知抗噪 DR**（仅对 **Actor** 注入高度图高斯噪声 `σ=1.6 cm` + 常值偏置 `±1.8 cm` + `5%` 丢点，**WorldModel / Critic / Reward / Termination 强制隔离使用 `clean_heightmap`**）；③ **`1.5×` 质心/编码器偏置**；④ **轮胎阵逐环境软接触刚度随机化（`geom_solref ∈ [0.025, 0.040]`）** + **居中/非足部碰障/平衡奖励加固**。`ClearanceFrame`、`BrickBarkPit` 与 `Flat` 保持 `v7` 最优权重。

| 编号 | 赛道 | 当前最佳检查点 | `nominal` (`0.5–1.3`) | `low_fric` (`0.25–0.45`) | `high_fric` (`1.4–2.2`) | `terrain_hm_dr` (噪声/偏置/丢点) | `wide_fric_terrain_dr` (综合+推扰) | 演示视频 |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 00 | `Flat` (`v7`) | `checkpoints/dog78_race/00_flat_v7/model_1000.pt` | `fails=0` (`\|dA\|=0.0094`) | — | — | — | — | — |
| 01 | `BalanceBeam` (`v8`) | `checkpoints/dog78_race/01_balance_beam_v8/model_525.pt` | **100.0%** (`99.5%`) | **83.6%** (`25.1%`, **+58.5%**) | **100.0%** (`91.7%`, **+8.3%**) | **100.0%** (`99.5%`) | `71.1%` (`85.9%`) | [`01_BalanceBeam.mp4`](videos/dog78_race/01_BalanceBeam.mp4) |
| 02 | `HighWall` (`v8`) | `checkpoints/dog78_race/02_high_wall_v8/model_600.pt` | **100.0%** (`100.0%`) | **99.6%** (`55.8%`, **+43.8%**) | **100.0%** (`100.0%`) | **100.0%** (`100.0%`) | **94.8%** (`96.9%`) | [`02_HighWall.mp4`](videos/dog78_race/02_HighWall.mp4) |
| 03 | `SteppingStones` (`v8`) | `checkpoints/dog78_race/03_stepping_stones_v8/model_525.pt` | **94.0%** (`93.2%`) | **63.2%** (`6.3%`, **10×**) | **95.5%** (`88.6%`, **+6.9%**) | **89.6%** (`56.6%`, **+33.0%**) | **45.5%** (`38.7%`) | [`03_SteppingStones.mp4`](videos/dog78_race/03_SteppingStones.mp4) |
| 04 | `ClearanceFrame` (`v7`) | `checkpoints/dog78_race/04_clearance_frame_v7/model_250.pt` | **100.0%** | **100.0%** | **100.0%** | **98.7%** | **99.2%** | [`04_ClearanceFrame.mp4`](videos/dog78_race/04_ClearanceFrame.mp4) |
| 05 | `GapAssembly` (`v8`) | `checkpoints/dog78_race/05_gap_assembly_v8/model_700.pt` | **100.0%** (`100.0%`) | **33.8%** (`0.6%`, **56×**) | **100.0%** (`13.1%`, **+86.9%**) | **100.0%** (`99.3%`) | **64.2%** (`52.5%`, **+11.7%**) | [`05_GapAssembly.mp4`](videos/dog78_race/05_GapAssembly.mp4) |
| 06 | `TireArray` (`v8`) | `checkpoints/dog78_race/06_tire_array_v8/model_500.pt` | **100.0%** (`87.6%`, **+12.4%**) | **89.9%** (`0.0%`, **+89.9%**) | **96.2%** (`31.0%`, **+65.2%**) | **99.3%** (`92.1%`, **+7.2%**) | **69.0%** (`46.3%`, **+22.7%**) | [`06_TireArray.mp4`](videos/dog78_race/06_TireArray.mp4) |
| 07 | `BrickBarkPit` (`v7`) | `checkpoints/dog78_race/07_brick_bark_pit_v7/model_1000.pt` | **99.0%** | **88.2%** | **88.6%** | **100.0%** | **100.0%** | [`07_BrickBarkPit.mp4`](videos/dog78_race/07_BrickBarkPit.mp4) |

> 括号内为改动前 `v7` 同口径盲测成绩；**7 关 `nominal` 平均完成率 `99.0%`、`terrain_hm_dr` 平均 `98.2%`、`high_fric (1.4–2.2)` 平均 `97.2%`、`low_fric (0.25–0.45)` 从 `25.1%` 暴涨至 `79.8%`、`wide_fric_terrain_dr` 平均 `77.7%`**。注：`06_tire_array_v8/model_500.pt` 在真实 **384-DoF 弹性轮胎** `1.5×` 刚度阻尼下 `16.76 s` 通关（`26.73 mm`, `max_gz=-0.843`）；若需 `1.0×` 弹性轮胎直通，仓库内同时保留 [`06_tire_array_v7/model_1400.pt`](checkpoints/dog78_race/06_tire_array_v7/)（`1.0×` `8.34 s` 通关）。

完整技术细节、非对称高度图隔离原理、各版对比及复现命令请参阅 **[`docs/DOG78_RACE_MODELS.md`](docs/DOG78_RACE_MODELS.md)**。

---

## 二、快速开始

```bash
# 1) 环境校验与静态零自碰撞校验
.venv/bin/python -B tools/check_install.py --device cuda
.venv/bin/python -B tools/verify_dog78_strict.py

# 2) 一键评估全部 7 关最佳模型（自动读取 checkpoints/dog78_race/ 下 v8/v7 精选权重）
.venv/bin/python -B tools/eval_dog78_all.py --device cuda:0 --num-envs 64 --seconds 40.0

# 3) 泛摩擦力、高度图抗噪与综合扰动盲测
.venv/bin/python -B tools/eval_dog78_dr_stress.py --device cuda:0 --num-envs 64 --seconds 30.0

# 4) 完整 384-DoF 弹性轮胎闭环验证（tire_array_elastic.xml）
MUJOCO_GL=egl .venv/bin/python -B tools/eval_elastic_384dof.py \
  --checkpoint checkpoints/dog78_race/06_tire_array_v8/model_500.pt \
  --stiffness 1.5 --damping 1.5 --seconds 25.0
```

---

## 三、上游来源与开源协议

- SuperMimic 与基础框架：[`Lain-Ego0/sdog_supermimic`](https://github.com/Lain-Ego0/sdog_supermimic) / [`kkmjj0721/quadruped_supermimic`](https://github.com/kkmjj0721/quadruped_supermimic)（MIT License）
- 78dog 机器人模型与 384-DoF 弹性外胎来源：[`NHK-DOT/78dog`](https://github.com/NHK-DOT/78dog)
- ROBOCON 2027 赛道原物件来源：[`xyls999/27rc-dog-race`](https://github.com/xyls999/27rc-dog-race)
