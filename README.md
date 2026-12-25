# xyls-supermimic-dog (`78dog` × `27rc-dog-race` × SuperMimic)

简体中文 | [78dog 详细技术手册](docs/DOG78_RACE_MODELS.md) | [原上游仓库中文文档](README_zh.md)

基于 **SuperMimic**（可微世界模型 + 策略优化）与 **MjLab / MuJoCo Warp**，将 **16 自由度四足轮腿机器人 `78dog`**（原重 **`32.760 kg`**，力矩硬限 **`31.7 / 34.4 / 9.0 N·m`**）适配至 **ROBOCON 2027 原物件全障碍切片赛道（`27rc-dog-race`）**，含 **NHK-DOT/78dog** 最新 `165/70R13` **384 自由度弹性空心外胎**。

本仓库内置：
- **8 个实训验证的最佳模型权重**（`checkpoints/dog78_race/`：`v10` 跨栏蛙跳/梅花桩桩心稳步 2 关 + `v9` 轮胎防骑肚居中 1 关 + `v8` 泛化加固 2 关 + `v7` 稳健保留 3 关，均附 `task_config.json`）
- **7 条原物件赛道实录跟拍视频**（`videos/dog78_race/`：全部经逐帧画面核验）
- **全套训练代码、泛摩擦/地形随机化压力测试工具 (`tools/eval_dog78_dr_stress.py`) 与 384-DoF 弹性胎验证脚本 (`tools/eval_elastic_384dof.py`)**

---

## 一、`v8` 泛摩擦与地形随机化加固成绩总览（64 环境 × 30s，对比 `v7`）

> **`v8` 核心升级**：针对 5 个对极端摩擦/感知噪声敏感的赛道（`BalanceBeam`、`HighWall`、`SteppingStones`、`GapAssembly`、`TireArray`），引入：① **配对泛摩擦 `μ ∈ [0.25, 1.80]`**（每环境同步随机化轮子与所有地面/障碍物碰撞体）；② **非对称感知抗噪 DR**（仅对 **Actor** 注入高度图高斯噪声 `σ=1.6 cm` + 常值偏置 `±1.8 cm` + `5%` 丢点，**WorldModel / Critic / Reward / Termination 强制隔离使用 `clean_heightmap`**）；③ **`1.5×` 质心/编码器偏置**；④ **轮胎阵逐环境软接触刚度随机化（`geom_solref ∈ [0.025, 0.040]`）** + **居中/非足部碰障/平衡奖励加固**。`ClearanceFrame`、`BrickBarkPit` 与 `Flat` 保持 `v7` 最优权重。

| 编号 | 赛道 | 当前最佳检查点 | `nominal` (`0.5–1.3`) | `low_fric` (`0.25–0.45`) | `high_fric` (`1.4–2.2`) | `terrain_hm_dr` (噪声/偏置/丢点) | `wide_fric_terrain_dr` (综合+推扰) | 演示视频 |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 00 | `Flat` (`v7`) | `checkpoints/dog78_race/00_flat_v7/model_1000.pt` | `fails=0` (`\|dA\|=0.0094`) | — | — | — | — | — |
| 01 | `BalanceBeam` (`v8`) | `checkpoints/dog78_race/01_balance_beam_v8/model_525.pt` | **100.0%** (`99.5%`) | **83.6%** (`25.1%`, **+58.5%**) | **100.0%** (`91.7%`, **+8.3%**) | **100.0%** (`99.5%`) | `71.1%` (`85.9%`) | [`01_BalanceBeam.mp4`](videos/dog78_race/01_BalanceBeam.mp4) |
| 02 | `HighWall` (`v10`) | `checkpoints/dog78_race/02_high_wall_v10/model_900.pt` | **100.0%** (`col 0.003`, `tilt 6.10°`) | **99.6%** (`99.6%`) | **100.0%** (`100.0%`) | **100.0%** (`100.0%`) | **95.3%** (`94.8%`) | [`02_HighWall.mp4`](videos/dog78_race/02_HighWall.mp4) |
| 03 | `SteppingStones` (`v10`) | `checkpoints/dog78_race/03_stepping_stones_v10/model_600.pt` | **100.0%** (`89.6%`, `col 0.003`) | **89.6%** (`63.2%`, **+26.4%**) | **96.9%** (`95.5%`) | **100.0%** (`89.6%`, **+10.4%**) | `42.1%` (`45.5%`) | [`03_SteppingStones.mp4`](videos/dog78_race/03_SteppingStones.mp4) |
| 04 | `ClearanceFrame` (`v7`) | `checkpoints/dog78_race/04_clearance_frame_v7/model_250.pt` | **100.0%** | **100.0%** | **100.0%** | **98.7%** | **99.2%** | [`04_ClearanceFrame.mp4`](videos/dog78_race/04_ClearanceFrame.mp4) |
| 05 | `GapAssembly` (`v8`) | `checkpoints/dog78_race/05_gap_assembly_v8/model_700.pt` | **100.0%** (`100.0%`) | **33.8%** (`0.6%`, **56×**) | **100.0%** (`13.1%`, **+86.9%**) | **100.0%** (`99.3%`) | **64.2%** (`52.5%`, **+11.7%**) | [`05_GapAssembly.mp4`](videos/dog78_race/05_GapAssembly.mp4) |
| 06 | `TireArray` (`v9`) | `checkpoints/dog78_race/06_tire_array_v9/model_300.pt` | **97.0%** (`82.4%`, **+14.5%**) | **65.9%** (`47.0%`, **+18.9%**) | **76.6%** (`56.6%`, **+20.0%**) | **96.2%** (`62.7%`, **+33.5%**) | **51.5%** (`34.0%`, **+17.5%**) | [`06_TireArray.mp4`](videos/dog78_race/06_TireArray.mp4) |
| 07 | `BrickBarkPit` (`v7`) | `checkpoints/dog78_race/07_brick_bark_pit_v7/model_1000.pt` | **99.0%** | **88.2%** | **88.6%** | **100.0%** | **100.0%** | [`07_BrickBarkPit.mp4`](videos/dog78_race/07_BrickBarkPit.mp4) |

> **`v10` 新晋亮点**（保留更优的 `GapAssembly v8`、`TireArray v9`、`BrickBarkPit v7`）：
> - **`HighWall v10/model_900.pt`**（双轮同高落顶 + 四足同步蛙跳冲量 + 柔和落地）：`100.0% (516/516)`，磕碰率 **`0.008 → 0.003 (-63%)`**、平均倾角 **`9.91° → 6.10° (-38%)`**、落地冲击 `foot_spike` **`33.1 → 29.6 N (-11%)`**、重心抖动 **`68.7 → 61.2 mm`**，`wide_dr` 达 **`95.3%`**。
> - **`SteppingStones v10/model_600.pt`**（降速 20% + 四周 `±5.5 cm` 桩心探测奖励 + 高抬脚 + 稳态加强）：`nominal` **`89.6% → 100.0% (64/64)`**、`low_fric` **`63.2% → 89.6% (+26.4%)`**、`terrain_hm_dr` **`89.6% → 100.0% (+10.4%)`**，磕碰率 **`0.016 → 0.003 (-81%)`**，倾角 **`4.16° → 3.07° (-26%)`**。
> - **`TireArray v9/model_300.pt`**：在真实 **384-DoF 弹性轮胎 `0.75× / 1.0× / 1.5×`** 三档刚度下全部直通终点（`v10` 软锁轮版虽在软接触达 `100.0%`，但在弹性胎上推进受限，故默认保留 `v9d_300`）。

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
  --checkpoint checkpoints/dog78_race/06_tire_array_v9/model_300.pt \
  --stiffness 1.0 --damping 1.0 --seconds 25.0
```

---

## 三、上游来源与开源协议

- SuperMimic 与基础框架：[`Lain-Ego0/sdog_supermimic`](https://github.com/Lain-Ego0/sdog_supermimic) / [`kkmjj0721/quadruped_supermimic`](https://github.com/kkmjj0721/quadruped_supermimic)（MIT License）
- 78dog 机器人模型与 384-DoF 弹性外胎来源：[`NHK-DOT/78dog`](https://github.com/NHK-DOT/78dog)
- ROBOCON 2027 赛道原物件来源：[`xyls999/27rc-dog-race`](https://github.com/xyls999/27rc-dog-race)
