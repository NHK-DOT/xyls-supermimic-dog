# xyls-supermimic-dog (`78dog` × `27rc-dog-race` × SuperMimic)

简体中文 | [78dog 详细技术手册](docs/DOG78_RACE_MODELS.md) | [原上游仓库中文文档](README_zh.md)

基于 **SuperMimic**（可微世界模型 + 策略优化）与 **MjLab / MuJoCo Warp**，将 **16 自由度四足轮腿机器人 `78dog`** 适配至 **ROBOCON 2027 原物件全障碍切片赛道（`27rc-dog-race`）**。

本仓库内置：
- **8 个实训验证的 `v7` 最佳模型权重**（`checkpoints/dog78_race/`：1 个平地先验模型 + 7 个分赛道专项模型，均附完整 `task_config.json`）
- **7 条原物件赛道实录跟拍视频**（`videos/dog78_race/`：单趟连续、无调试球；其中 **`06_TireArray.mp4` 实录于完整 384 自由度弹性轮胎 `tire_array_elastic.xml`**）
- **全套训练代码、推理/评测代码、384-DoF 弹性轮胎闭环验证脚本、MuJoCo 资产构建工具与配置文件**

---

## 一、8 个最佳模型与 7 关严格完成率汇总（`v7`）

> **所有成绩均在原重整机 `32.760 kg`（恢复四轮各 `2.1 kg` 原质量与惯量）、非对称电机力矩硬限 `31.7 / 34.4 N·m`（轮毂 `9.0 N·m`）、64 并行环境 × 40s（物理域随机化：摩擦 `0.5~1.3`、质心偏移、编码器偏置 `±0.03 rad`、初始位姿扰动）下由 `tools/eval_dog78_all.py` 实测得到。**
>
> **`v7` 相对 `v6` 的核心改动**：① 接入 [`NHK-DOT/78dog`](https://github.com/NHK-DOT/78dog) 最新 `165/70R13` 弹性空心外胎（`tire_array_elastic.xml`，软接触代理训练 + **完整 384-DoF 弹性轮胎闭环评测与录屏**）；② 轮子改回 **`2.1 kg`** 原重（整机 `32.760 kg`），保持力矩限幅不变；③ 减少主动抬腿奖励（`leg_lift: 0.40→0.12`）、更多依靠轮毂驱动；④ 独木桥允许**最多 1 轮同时离桥/落地**（`off_count >= 2` 立即判死）；⑤ 降低前进奖励（`progress: 4.5→2.8`, `goal_bonus: 35→30`）、加强去抖与转弯/变动作降速（`action_rate=-0.22`, `dof_acc=-1.2e-5`, 转弯减速 `0.65`, `turn_surge_pen` / `action_change_surge_pen` @ `0.18 m/s`）；⑥ 新增双通道持续外力磕碰惩罚（非足部 `>20 N` 持续加倍；足轮仅罚冲击突变 `|ΔF|>100 N/step` 与持续过载 `>180 N`）。

| 序号 | 任务 ID | 模型角色 / 赛道 (`v7` 实测特征) | 最佳检查点目录 | 64 环境 × 40s 盲测完成率 | 实录跟拍视频 |
|---:|---|---|---|---:|---|
| 00 | `Dog78-Race-Flat` | **平地先验**（`\|dA\|=0.0094`，较 `v6` 平滑 5×，零摔倒） | [`checkpoints/dog78_race/00_flat_v7/`](checkpoints/dog78_race/00_flat_v7/) (`model_1000.pt`) | `vx=-0.052`, `\|dA\|=0.0094`, `col=0.0`, `fails=0` | — |
| 01 | `Dog78-Race-BalanceBeam` | **独木桥**（规则允许最多 1 轮离桥；实测 **全活帧 4 轮在桥 `max_off_alive=0`**，`herr=0.40°`, `lane=0.007m`） | [`checkpoints/dog78_race/01_balance_beam_v7/`](checkpoints/dog78_race/01_balance_beam_v7/) (`model_1200.pt`) | **99.2%** (`256 / 258`) | [`01_BalanceBeam.mp4`](videos/dog78_race/01_BalanceBeam.mp4) |
| 02 | `Dog78-Race-HighWall` | **高墙**（`32.76 kg` + `31.7/34.4 N·m` 两步平稳翻越 30 cm 竖墙，`herr=0.88°`, `lane=0.015m`） | [`checkpoints/dog78_race/02_high_wall_v7/`](checkpoints/dog78_race/02_high_wall_v7/) (`model_750.pt`) | **100.0%** (`761 / 761`) | [`02_HighWall.mp4`](videos/dog78_race/02_HighWall.mp4) |
| 03 | `Dog78-Race-SteppingStones` | **梅花桩**（`vx=0.282 m/s`, `col=0.022`, 慢速逐桩稳步零落地） | [`checkpoints/dog78_race/03_stepping_stones_v7/`](checkpoints/dog78_race/03_stepping_stones_v7/) (`model_600.pt`) | **93.9%** (`123 / 131`) | [`03_SteppingStones.mp4`](videos/dog78_race/03_SteppingStones.mp4) |
| 04 | `Dog78-Race-ClearanceFrame` | **限高门**（`\|dA\|=0.0254`, `herr=0.88°`, `lane=0.013m`, 低姿直线零碰杆通过） | [`checkpoints/dog78_race/04_clearance_frame_v7/`](checkpoints/dog78_race/04_clearance_frame_v7/) (`model_250.pt`) | **100.0%** (`494 / 494`) | [`04_ClearanceFrame.mp4`](videos/dog78_race/04_ClearanceFrame.mp4) |
| 05 | `Dog78-Race-GapAssembly` | **缺口跳台**（黄台摆正 90° 后受控轻跳落回绿平台，`vx=0.379`, **`col=0.002`, `gap_gnd=0`**） | [`checkpoints/dog78_race/05_gap_assembly_v7/`](checkpoints/dog78_race/05_gap_assembly_v7/) (`model_1050.pt`) | **100.0%** (`193 / 193`) | [`05_GapAssembly.mp4`](videos/dog78_race/05_GapAssembly.mp4) |
| 06 | `Dog78-Race-TireArray` | **轮胎阵**（**软接触盲测 100.0% + 完整 384-DoF 弹性轮胎闭环通关** `8.34s`, 压陷 **`32.75 mm`**, `vx=0.316`, `herr=1.36°`） | [`checkpoints/dog78_race/06_tire_array_v7/`](checkpoints/dog78_race/06_tire_array_v7/) (`model_1400.pt`) | **100.0%** (`230 / 230`) | [`06_TireArray.mp4`](videos/dog78_race/06_TireArray.mp4) |
| 07 | `Dog78-Race-BrickBarkPit` | **碎砖木屑坑**（沿用 `v6` 权重于 `32.76 kg` 实测：`vx=0.250 m/s` 慢爬过坑，`max_gz=-0.868`） | [`checkpoints/dog78_race/07_brick_bark_pit_v7/`](checkpoints/dog78_race/07_brick_bark_pit_v7/) (`model_1000.pt`) | **100.0%** (`125 / 125`) | [`07_BrickBarkPit.mp4`](videos/dog78_race/07_BrickBarkPit.mp4) |

- **7 条障碍赛道汇总**：**`2182 / 2192`** 回合通过（综合完成率 **99.54%**，**5 条赛道 100.0%**，`BalanceBeam` **99.2%**，`timeouts = 0`；较 `v6` `98.8%` 提升 `+0.74%`）。
- 完整物理约束、384-DoF 弹性轮胎压陷对比（`0.75× / 1.0× / 1.5×`）、独木桥髋部力矩遥测及训练/推理流程请参阅 **[`docs/DOG78_RACE_MODELS.md`](docs/DOG78_RACE_MODELS.md)**。

---

## 二、快速开始：推理、评测与复现训练

### 1. 环境准备（Linux x86_64 + NVIDIA GPU）

```bash
bash setup.sh --torch-backend cu130
export PATH="$HOME/.local/bin:$PATH"
.venv/bin/python -B tools/check_install.py --device cuda
.venv/bin/python -B tools/verify_dog78_strict.py
```

### 2. 直接用自带的 8 个最佳模型做推理与评测

```bash
# 一键运行全部 7 关 64 环境严格评测（自动加载 checkpoints/dog78_race/ 下 v7 最佳模型）
.venv/bin/python -B tools/eval_dog78_all.py --device cuda:0 --num-envs 64 --seconds 40.0

# 在 NHK-DOT/78dog 完整 384 自由度弹性轮胎（tire_array_elastic.xml）上闭环评测与录屏
MUJOCO_GL=egl .venv/bin/python -B tools/eval_elastic_384dof.py \
  --checkpoint checkpoints/dog78_race/06_tire_array_v7/model_1400.pt \
  --video-out videos/dog78_race/06_TireArray.mp4 --seconds 20.0

# 为其余指定赛道离屏录制单趟连贯跟拍视频
MUJOCO_GL=egl .venv/bin/python -B tools/eval_dog78_all.py \
  --tasks Dog78-Race-HighWall Dog78-Race-BalanceBeam --device cuda:0 --skip-eval --record-videos

# 交互式实时播放推理（示例：独木桥 / 限高门 / 平地先验）
.venv/bin/python scripts/play.py Dog78-Race-BalanceBeam \
  --checkpoint-file checkpoints/dog78_race/01_balance_beam_v7/model_1200.pt --num-envs 1
.venv/bin/python scripts/play.py Dog78-Race-ClearanceFrame \
  --checkpoint-file checkpoints/dog78_race/04_clearance_frame_v7/model_250.pt --num-envs 1
.venv/bin/python scripts/play.py Dog78-Race-Flat \
  --checkpoint-file checkpoints/dog78_race/00_flat_v7/model_1000.pt --num-envs 1
```

### 3. 训练代码入口

```bash
# 阶段一：训练平地先验模型
.venv/bin/python -B scripts/train.py Dog78-Race-Flat \
  --device cuda:0 --num-envs 2048 --max-iterations 1000 --save-interval 500 --run-name v7_flat

# 阶段二：热启动批量训练各切片赛道专项模型
.venv/bin/python -B tools/train_dog78_tracks.py \
  --tasks Dog78-Race-BalanceBeam Dog78-Race-HighWall Dog78-Race-SteppingStones \
          Dog78-Race-ClearanceFrame Dog78-Race-GapAssembly Dog78-Race-TireArray Dog78-Race-BrickBarkPit \
  --device cuda:0 --num-envs 2048 --iterations 1200 --save-interval 400 \
  --checkpoint checkpoints/dog78_race/00_flat_v7/model_1000.pt --tag v7
```

---

## 三、核心代码与配置索引

| 模块类别 | 关键文件 | 说明 |
|---|---|---|
| **最佳模型与视频** | [`checkpoints/dog78_race/`](checkpoints/dog78_race/) · [`videos/dog78_race/`](videos/dog78_race/) | 8 个最佳 `v7` `.pt` + `task_config.json` 与 7 条实录 MP4 |
| **机器人与赛道资产** | [`src/assets/robots/dog78/`](src/assets/robots/dog78/) · [`src/assets/terrains/rc2027/`](src/assets/terrains/rc2027/) | `32.760 kg` 78dog XML/STL、27rc-dog-race 原物件与 `tire_array_elastic.xml`（384-DoF 弹性胎） |
| **核心配置** | [`src/config/dog78/dog78_race_config.py`](src/config/dog78/dog78_race_config.py) · [`src/tasks/locomotion/dog78_race/config/train_cfg.py`](src/tasks/locomotion/dog78_race/config/train_cfg.py) | 控制缩放、力矩硬限、域随机化、严格终止阈值、奖励权重与注册任务 |
| **训练与环境/MDP** | [`scripts/train.py`](scripts/train.py) · [`tools/train_dog78_tracks.py`](tools/train_dog78_tracks.py) · [`src/tasks/locomotion/dog78_race/`](src/tasks/locomotion/dog78_race/) | SuperMimic 世界模型、双层高度扫描、双通道持续磕碰奖励与严格终止逻辑 |
| **推理、评测与诊断** | [`scripts/play.py`](scripts/play.py) · [`tools/eval_dog78_all.py`](tools/eval_dog78_all.py) · [`tools/eval_elastic_384dof.py`](tools/eval_elastic_384dof.py) · [`tools/verify_dog78_strict.py`](tools/verify_dog78_strict.py) | 策略加载、64 环境评测、384-DoF 弹性轮胎闭环验证、跟拍录屏与自碰撞校验 |
| **SuperMimic 算法核心** | [`agents/supermimic/`](agents/supermimic/) | 可微世界模型、Actor-Critic 与 Replay Buffer |

---

## 四、上游来源与开源协议

- 上游 SuperMimic 与基础框架：[`Lain-Ego0/sdog_supermimic`](https://github.com/Lain-Ego0/sdog_supermimic) / [`kkmjj0721/quadruped_supermimic`](https://github.com/kkmjj0721/quadruped_supermimic)（MIT License）
- 78dog 机器人模型与 384-DoF 弹性外胎来源：[`NHK-DOT/78dog`](https://github.com/NHK-DOT/78dog)
- ROBOCON 2027 赛道原物件来源：[`xyls999/27rc-dog-race`](https://github.com/xyls999/27rc-dog-race)
