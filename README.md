# xyls-supermimic-dog (`78dog` × `27rc-dog-race` × SuperMimic)

简体中文 | [78dog 详细技术手册](docs/DOG78_RACE_MODELS.md) | [原上游仓库中文文档](README_zh.md)

基于 **SuperMimic**（可微世界模型 + PPO 策略学习）与 **MjLab / MuJoCo Warp**，将 **16 自由度四足轮腿机器人 `78dog`** 适配至 **ROBOCON 2027 原物件全障碍切片赛道（`27rc-dog-race`）**。

本仓库内置：
- **8 个实训验证的最佳模型权重**（`checkpoints/dog78_race/`：1 个平地先验模型 + 7 个分赛道专项模型，均附完整 `task_config.json`）
- **7 条原物件赛道实录跟拍视频**（`videos/dog78_race/`：单趟连续、无调试球、真机合规步态）
- **全套训练代码、推理/评测代码、MuJoCo 资产构建工具与配置文件**

---

## 一、8 个最佳模型与 7 关严格完成率汇总

> **所有成绩均在 64 并行环境 × 40s（物理域随机化：摩擦 `0.5~1.3`、质心偏移、编码器偏置 `±0.03 rad`、初始位姿扰动）下由 `tools/eval_dog78_all.py` 实测得到；本版（`v6`，除 `HighWall` 保留 `v5` 最佳两步翻墙模型外其余全面重训）主打「降碰撞、减突变、不冲坡、稳步过」：引入车身线加速度平方惩罚 `lin_acc_sq` 与紧致速度跟踪（`overspeed=-12.0`, `action_rate=-0.16`, `dof_acc=-8e-6`, `base_contact=-6.0`, `ang_vel_xy=-0.60`），限高门严控直线不左右摇摆，轮胎阵收紧居中禁绕并高抬腿跨过，梅花桩全稳步杜绝飞越，转弯限速降加速，碎砖坑慢爬走完，同时沿用 `31.7/34.4 N·m` 非对称力矩硬限、单轮 `-1 kg` 减重与 `GapAssembly` 摆正零触底规则。**

| 序号 | 任务 ID | 模型角色 / 赛道 (`v6` 严格实测特征) | 最佳检查点目录 | 64 环境 × 40s 盲测完成率 | 实录跟拍视频 |
|---:|---|---|---|---:|---|
| 00 | `Dog78-Race-Flat` | **平地先验**（`\|dA\|=0.0486`，平稳降速自然轮腿步态） | [`checkpoints/dog78_race/00_flat_v6/`](checkpoints/dog78_race/00_flat_v6/) (`model_1000.pt`) | `vx=0.055`, `\|w\|=3.77`, `fails=0` | — |
| 01 | `Dog78-Race-BalanceBeam` | **独木桥**（**严苛四轮全在桥内 `\|y\|<=0.200m, z∈[0.148,0.198]`**，四肢靠中稳步过桥） | [`checkpoints/dog78_race/01_balance_beam_v6/`](checkpoints/dog78_race/01_balance_beam_v6/) (`model_1200.pt`) | **89.1%** (`278 / 312`) | [`01_BalanceBeam.mp4`](videos/dog78_race/01_BalanceBeam.mp4) |
| 02 | `Dog78-Race-HighWall` | **高墙**（保留 `v5` 佳作：`31.7 N·m` 限幅 + 减重 `4 kg` 下两步平稳翻越 30 cm 竖墙） | [`checkpoints/dog78_race/02_high_wall_v5/`](checkpoints/dog78_race/02_high_wall_v5/) (`model_1400.pt`) | **99.7%** (`2003 / 2009`) | [`02_HighWall.mp4`](videos/dog78_race/02_HighWall.mp4) |
| 03 | `Dog78-Race-SteppingStones` | **梅花桩**（`vx=0.317 m/s`, `\|w\|=3.97`, 保持双足以上稳态支撑、零飞越零踏空） | [`checkpoints/dog78_race/03_stepping_stones_v6/`](checkpoints/dog78_race/03_stepping_stones_v6/) (`model_1200.pt`) | **100.0%** (`137 / 137`) | [`03_SteppingStones.mp4`](videos/dog78_race/03_SteppingStones.mp4) |
| 04 | `Dog78-Race-ClearanceFrame` | **限高门**（严控直线零左右摇摆 `herr=0.55°`, `lane=0.009m`, 低姿平稳钻杆后复立） | [`checkpoints/dog78_race/04_clearance_frame_v6/`](checkpoints/dog78_race/04_clearance_frame_v6/) (`model_200.pt`) | **100.0%** (`345 / 345`) | [`04_ClearanceFrame.mp4`](videos/dog78_race/04_ClearanceFrame.mp4) |
| 05 | `Dog78-Race-GapAssembly` | **缺口跳台**（上台摆正至 **`1.3°`** 后受控轻跳落回绿平台，`vx=0.431`, **`col=0.004`, 零触沟底**） | [`checkpoints/dog78_race/05_gap_assembly_v6/`](checkpoints/dog78_race/05_gap_assembly_v6/) (`model_1400.pt`) | **100.0%** (`246 / 246`) | [`05_GapAssembly.mp4`](videos/dog78_race/05_GapAssembly.mp4) |
| 06 | `Dog78-Race-TireArray` | **轮胎阵**（禁止绕行，`lane_half_width=0.18m`, 正面中线高抬腿跨胎 `vx=0.347`, `herr=0.79°`） | [`checkpoints/dog78_race/06_tire_array_v6/`](checkpoints/dog78_race/06_tire_array_v6/) (`model_1050.pt`) | **98.8%** (`253 / 256`) | [`06_TireArray.mp4`](videos/dog78_race/06_TireArray.mp4) |
| 07 | `Dog78-Race-BrickBarkPit` | **碎砖木屑坑**（`vx=0.268 m/s` 慢爬过坑，`max_gz=-0.941`, 全程平直零倾覆） | [`checkpoints/dog78_race/07_brick_bark_pit_v6/`](checkpoints/dog78_race/07_brick_bark_pit_v6/) (`model_1000.pt`) | **100.0%** (`157 / 157`) | [`07_BrickBarkPit.mp4`](videos/dog78_race/07_BrickBarkPit.mp4) |

- **7 条障碍赛道汇总**：`3419 / 3462` 回合通过（综合完成率 **98.8%**，**4 条赛道 100.0%**，`timeouts = 0`）。
- 完整架构剖析、物理限位依据、实测步态遥测及独木桥几何分析请参阅 **[`docs/DOG78_RACE_MODELS.md`](docs/DOG78_RACE_MODELS.md)**。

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
# 一键运行全部 7 关 64 环境严格评测（自动加载 checkpoints/dog78_race/ 下最佳模型）
.venv/bin/python -B tools/eval_dog78_all.py --device cuda:0 --num-envs 64 --seconds 40.0

# 为指定赛道离屏录制单趟连贯跟拍视频
MUJOCO_GL=egl .venv/bin/python -B tools/eval_dog78_all.py \
  --tasks Dog78-Race-HighWall Dog78-Race-BalanceBeam --device cuda:0 --skip-eval --record-videos

# 交互式实时播放推理（示例：独木桥 / 限高门 / 平地先验）
.venv/bin/python scripts/play.py Dog78-Race-BalanceBeam \
  --checkpoint-file checkpoints/dog78_race/01_balance_beam_v6/model_1200.pt --num-envs 1
.venv/bin/python scripts/play.py Dog78-Race-ClearanceFrame \
  --checkpoint-file checkpoints/dog78_race/04_clearance_frame_v6/model_200.pt --num-envs 1
.venv/bin/python scripts/play.py Dog78-Race-Flat \
  --checkpoint-file checkpoints/dog78_race/00_flat_v6/model_1000.pt --num-envs 1
```

### 3. 训练代码入口

```bash
# 阶段一：训练平地先验模型
.venv/bin/python -B scripts/train.py Dog78-Race-Flat \
  --device cuda:0 --num-envs 2048 --max-iterations 1000 --save-interval 500 --run-name v6_flat

# 阶段二：热启动批量训练各切片赛道专项模型
.venv/bin/python -B tools/train_dog78_tracks.py \
  --tasks Dog78-Race-BalanceBeam Dog78-Race-HighWall Dog78-Race-SteppingStones \
          Dog78-Race-ClearanceFrame Dog78-Race-GapAssembly Dog78-Race-TireArray Dog78-Race-BrickBarkPit \
  --device cuda:0 --num-envs 2048 --iterations 1500 --save-interval 500 \
  --checkpoint checkpoints/dog78_race/00_flat_v6/model_1000.pt --tag v6
```

---

## 三、核心代码与配置索引

| 模块类别 | 关键文件 | 说明 |
|---|---|---|
| **最佳模型与视频** | [`checkpoints/dog78_race/`](checkpoints/dog78_race/) · [`videos/dog78_race/`](videos/dog78_race/) | 8 个最佳 `.pt` + `task_config.json` 与 7 条实录 MP4 |
| **机器人与赛道资产** | [`src/assets/robots/dog78/`](src/assets/robots/dog78/) · [`src/assets/terrains/rc2027/`](src/assets/terrains/rc2027/) | 78dog XML/STL、27rc-dog-race 原物件裁剪与赛道航点配置 |
| **核心配置** | [`src/config/dog78/dog78_race_config.py`](src/config/dog78/dog78_race_config.py) · [`src/tasks/locomotion/dog78_race/config/train_cfg.py`](src/tasks/locomotion/dog78_race/config/train_cfg.py) | 控制缩放、软限位因子、域随机化、严格终止阈值、奖励权重与 9 个注册任务 |
| **训练与环境/MDP** | [`scripts/train.py`](scripts/train.py) · [`tools/train_dog78_tracks.py`](tools/train_dog78_tracks.py) · [`src/tasks/locomotion/dog78_race/`](src/tasks/locomotion/dog78_race/) | SuperMimic 世界模型、双层高度扫描、奖励函数与严格判定逻辑 |
| **推理、评测与诊断** | [`scripts/play.py`](scripts/play.py) · [`tools/eval_dog78_all.py`](tools/eval_dog78_all.py) · [`tools/diag_dog78.py`](tools/diag_dog78.py) · [`tools/verify_dog78_strict.py`](tools/verify_dog78_strict.py) | 策略加载、ONNX/部署导出、64 环境评测、跟拍录屏与逐帧物理诊断 |
| **SuperMimic 算法核心** | [`agents/supermimic/`](agents/supermimic/) | 可微世界模型、Actor-Critic 与 Replay Buffer |

---

## 四、上游来源与开源协议

- 上游 SuperMimic 与基础框架：[`Lain-Ego0/sdog_supermimic`](https://github.com/Lain-Ego0/sdog_supermimic) / [`kkmjj0721/quadruped_supermimic`](https://github.com/kkmjj0721/quadruped_supermimic)（MIT License）
- 78dog 机器人模型来源：[`NHK-DOT/78dog`](https://github.com/NHK-DOT/78dog)
- ROBOCON 2027 赛道原物件来源：[`xyls999/27rc-dog-race`](https://github.com/xyls999/27rc-dog-race)
