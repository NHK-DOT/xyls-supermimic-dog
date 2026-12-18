# 78dog × 27rc-dog-race SuperMimic 训练与推理说明

本文档详细记录本仓库中基于 **SuperMimic** 框架（可微世界模型 + PPO 策略）为 **NHK-DOT/78dog**（16 自由度四足轮腿机器人）在 **xyls999/27rc-dog-race** 原物件障碍赛道（ROBOCON 2027 赛规）上训练得到的 **1+7 组最佳模型**、对应视频、物理约束细节、训练流程、推理/评测方法及配置文件说明。

---

## 一、8 个最佳模型总览（1 个平地先验 + 7 个分赛道专项模型）

每个模型目录均包含权重文件 `model_*.pt` 与其配套的 `task_config.json`（推理播放与导出时会自动读取同目录下的 `task_config.json`）。

| 编号 | 任务标识 (`task_id`) | 角色/障碍（`v4` 严格实测行为） | 本地模型路径 | 64 环境 × 25s 严格盲测表现 | 对应演示视频 |
|---:|---|---|---|---|---|
| 00 | `Dog78-Race-Flat` | 平地自然轮腿先验（释放真轮抑制，去碎步） | `checkpoints/dog78_race/00_flat_v4/model_1500.pt` | `Mean reward=90.72`, `ep_len=600.0`, `failures=0`, `vel_rmse=0.0706`, `\|dA\|=0.0971` | — |
| 01 | `Dog78-Race-BalanceBeam` | 独木桥（严苛四轮全在 `\|y\|<=0.200m, z∈[0.148,0.198]`，四肢靠中奖励） | `checkpoints/dog78_race/01_balance_beam_v4/model_1500.pt` | **92.5%** (`546 / 590`), `mean_prog=3.773 m`, `col=0.020`, `max_gz=-0.972` | [`videos/dog78_race/01_BalanceBeam.mp4`](../videos/dog78_race/01_BalanceBeam.mp4) |
| 02 | `Dog78-Race-HighWall` | 高墙（30 cm 竖墙前腿先上、后腿二段翻越） | `checkpoints/dog78_race/02_high_wall_v4/model_1800.pt` | **99.8%** (`831 / 833`), `mean_prog=2.309 m`, `col=0.066` | [`videos/dog78_race/02_HighWall.mp4`](../videos/dog78_race/02_HighWall.mp4) |
| 03 | `Dog78-Race-SteppingStones` | 梅花桩（更慢控速 `0.26~0.36 m/s`，高位直立 `~0.54 m`，单轮零触地） | `checkpoints/dog78_race/03_stepping_stones_v4/model_1400.pt` | **94.5%** (`190 / 201`), `mean_prog=4.283 m`, `max_gz=-0.953` | [`videos/dog78_race/03_SteppingStones.mp4`](../videos/dog78_race/03_SteppingStones.mp4) |
| 04 | `Dog78-Race-ClearanceFrame` | 限高门（门外直立 `~0.34 m`，12 点密集扫杆仅在三杆跨距内低姿钻杆） | `checkpoints/dog78_race/04_clearance_frame_v4/model_1200.pt` | **97.7%** (`835 / 855`), `mean_prog=2.197 m`, `max_gz=-0.883` | [`videos/dog78_race/04_ClearanceFrame.mp4`](../videos/dog78_race/04_ClearanceFrame.mp4) |
| 05 | `Dog78-Race-GapAssembly` | 缺口跳台（先上坡转正 90° 再单次四足腾空跨过 `0.36 m` 缺口） | `checkpoints/dog78_race/05_gap_assembly_v4/model_1800.pt` | **98.4%** (`252 / 256`), `mean_prog=4.185 m`, `\|dA\|=0.1744` | [`videos/dog78_race/05_GapAssembly.mp4`](../videos/dog78_race/05_GapAssembly.mp4) |
| 06 | `Dog78-Race-TireArray` | 轮胎阵（平顺跨胎通过，`col=0.087`） | `checkpoints/dog78_race/06_tire_array_v4/model_1600.pt` | **96.6%** (`674 / 698`), `mean_prog=3.220 m` | [`videos/dog78_race/06_TireArray.mp4`](../videos/dog78_race/06_TireArray.mp4) |
| 07 | `Dog78-Race-BrickBarkPit` | 碎砖木屑坑（控速通过松软 3D 碎砖坑道，`vx=0.541 m/s`） | `checkpoints/dog78_race/07_brick_bark_pit_v4/model_1800.pt` | **98.0%** (`193 / 197`), `mean_prog=3.872 m` | [`videos/dog78_race/07_BrickBarkPit.mp4`](../videos/dog78_race/07_BrickBarkPit.mp4) |

> 7 关综合统计：总计 **`3521 / 3630`** 回合通过（综合通过率 **97.0%**，`timeouts = 0`）。所有盲测均启用物理域随机化（摩擦 `0.5~1.3`、质心偏移、编码器偏置 `±0.03 rad`、初始位姿随机扰动）。

---

## 二、真机对齐与防作弊关键约束（物理/规则）

1. **关节机械限位与自碰撞**（[`tools/build_dog78_asset.py`](../tools/build_dog78_asset.py)、[`src/assets/robots/dog78/xmls/dog78.xml`](../src/assets/robots/dog78/xmls/dog78.xml)、[`src/assets/robots/dog78/dog78_reference.py`](../src/assets/robots/dog78/dog78_reference.py)）：
   - `hip` 限定为左 `[-0.18, 0.75]` / 右 `[-0.75, 0.18]`（允许在独木桥微幅内收使四轮落入 `0.40 m` 桥宽，同时严禁髋部大角度外翻劈叉）；
   - `thigh` 限定为前 `[-0.35, 2.15]` / 后 `[-2.15, 0.35]`；`calf` 限定为前 `[-3.10, -0.50]` / 后 `[0.50, 3.10]`，开启自碰撞（`conaffinity=1`）并调高软限位因子 `soft_joint_pos_limit_factor=0.96`。
2. **禁止绕路、防倾覆平衡与全非足部碰撞约束**（[`src/assets/terrains/rc2027/tracks.py`](../src/assets/terrains/rc2027/tracks.py)、[`src/tasks/locomotion/dog78_race/dog78_race_env_cfg.py`](../src/tasks/locomotion/dog78_race/dog78_race_env_cfg.py)）：
   - 收紧各切片赛道 `lane_half_width`（`balance_beam=0.22`, `high_wall=0.22`, `gap_assembly=0.24`, `clearance_frame=0.28`, `stepping_stones=0.30`, `brick_bark_pit=0.30`, `tire_array=0.34`）；
   - 将全地形倾角截断收紧至 `max_tilt_gravity_z = -0.78`（仅高墙攀爬与跳台腾空窗口放宽至 `-0.60`），完赛判定要求机身直立（`gravity_z < -0.90`）、高度达标（`base_h >= 0.17 m`）且至少双轮有效接触；
   - 在 `v4` 版中解除轮速强制抑制（`wheel_vel_governor_enabled=False`, `wheel_speed=0.0`），并将平滑正则收紧为 `action_rate=-0.025`, `torques=-5e-4`, `dof_acc=-1.5e-6`，同时加入通用反蹭步/反原地摇晃项 `wall_stall`（停滞时清零跟踪并惩罚后退）与全非足部碰撞惩罚。
3. **独木桥 / 高墙 / 梅花桩 / 缺口跳台 / 限高门专项约束**（[`src/tasks/locomotion/dog78_race/mdp/reference_task.py`](../src/tasks/locomotion/dog78_race/mdp/reference_task.py)、[`reference_rewards.py`](../src/tasks/locomotion/dog78_race/mdp/reference_rewards.py)）：
   - **独木桥（`v4` 严苛内收版）**：保留 [`obstacle_course_2027.xml`](../src/assets/terrains/rc2027/xmls/obstacle_course_2027.xml) 原始 `0.40 m`（`±0.20 m`）桥宽与 `dog78.xml` 原始 `±0.18 rad` 髋关节限位；通过高挺窄站姿运动学（`stand_z = 0.525 m`, 四轮理论横向可内收至 `|y|=0.1885 m`）与连续“四肢越靠桥中奖励越高”引导（`feet_center_closeness`, `feet_center_all4`, `worst_foot_margin`, `beam_axis_lock`），并在桥段强制要求**四轮必须同时落在 `|y| <= 0.200 m` 且 `z ∈ [0.148, 0.198]` 内（`beam_strict_death=True`）**，最终在无软约束盲测下实现 **92.5%** 通关；
   - **高墙（两步翻越）**：将原一步猛冲改为前足先上 `0.30 m` 高墙顶部、后足二段跟进翻越（**99.8%**）；
   - **梅花桩**：进入桩区后**任意 1 只轮子触地即立刻终止**，`v4` 将参考巡航速度降至 **`0.26~0.36 m/s`**（评测 `0.31 m/s`），抬高并稳定参考支撑高度 `eff_support_z >= 0.20`（机身高位 `~0.54 m`），达到 **94.5%** 完成率；
   - **缺口跳台（先转正再跳）**：上斜坡后强制先将航向转正至面向绿色落台方向（禁止边转弯边乱跳），到边沿稳定后再执行单次四足腾空跨越 `0.36 m` 缺口（**98.4%**）；
   - **限高门（12 点密集扫杆）**：保留门前门后 `~0.34 m` 自然直立步态，仅在三道 `0.29 m` 横杆跨距（`-0.35..+0.55 m`）使用密集采样 `clr_near` 触发深蹲钻杆与出杆复立（**97.7%**）。

---

## 三、目录结构与核心代码地图

```text
├── checkpoints/dog78_race/              # 8 个最佳模型权重与各自 task_config.json
├── videos/dog78_race/                   # 7 条赛道跟拍演示视频 (01~07 *.mp4)
├── docs/DOG78_RACE_MODELS.md            # 本文档
├── scripts/
│   ├── train.py                         # 统一训练入口 (支持 Dog78-Race-* / SDog / Go2)
│   └── play.py                          # 统一策略推理、3D可视化与录屏入口
├── tools/
│   ├── build_dog78_asset.py             # 从 78dog 原始 STL/MJCF 转换为正向 +X MjLab 资产
│   ├── verify_dog78_strict.py           # 静态站立/深蹲自碰撞与适配器完整性校验
│   ├── train_dog78_tracks.py            # 分赛道批量顺序训练与 64 环境自动评测脚本
│   ├── eval_dog78_all.py                # 一键离线评测 7 条赛道模型并支持单趟连贯录屏
│   └── diag_dog78.py                    # 逐帧物理指标/接触力离线诊断工具
└── src/
    ├── assets/
    │   ├── robots/dog78/                # 78dog XML、STL 网格与 MjLab 实体定义
    │   └── terrains/rc2027/             # 27rc-dog-race 原物件 XML 裁剪与 7 赛道航点图
    ├── config/dog78/
    │   └── dog78_race_config.py         # 控制增益、域随机化、严格终止阈值与奖励权重配置
    └── tasks/locomotion/dog78_race/
        ├── cli.py                       # 训练 CLI 解析
        ├── config/train_cfg.py          # 9 个注册任务标识与超参配置
        ├── dog78_race_env_cfg.py        # 底层仿真、接触传感器、域随机化与跟拍相机装配
        ├── mdp/
        │   ├── state_spec.py            # 物理状态张量切片、16DoF 索引与前向积分运动学
        │   ├── terrains.py              # 支撑高度场与低矮限高扫描场（双层高度图）
        │   ├── commands.py              # 沿赛道中心线的航点前瞻速度指令生成
        │   ├── reference_task.py        # 观测、双层高度图、动态推理与严格终止逻辑
        │   ├── reference_rewards.py     # SuperMimic 步态正则、限高深蹲与防跨骑/落桩奖励
        │   └── structured_dynamics.py   # 世界模型输入输出适配器
        └── rl/
            ├── checkpoints.py           # 检查点恢复、部署导出 (TorchScript/ONNX 元数据)
            ├── evaluation.py            # 64 并行环境闭环盲测统计
            ├── playback.py              # 无调试球跟拍录制与本地播放封装
            ├── training.py              # SuperMimic 世界模型 + PPO 训练循环装配
            └── transition_adapter.py    # 底层 MjLab 环境到 SuperMimic 转移接口适配
```

---

## 四、训练、推理与评测命令

以下命令均在仓库根目录运行（需先通过 `bash setup.sh --torch-backend cu130` 准备环境，或使用已安装的 `.venv/bin/python`）：

### 1. 直接推理与一键评测（使用本仓库内置的 8 个最佳模型）

```bash
# 1) 验证静态零自碰撞与任务适配器结构
.venv/bin/python -B tools/verify_dog78_strict.py

# 2) 一键评测全部 7 个赛道最佳模型（默认优先读取 checkpoints/dog78_race/）
.venv/bin/python -B tools/eval_dog78_all.py --device cuda:0 --num-envs 64 --seconds 25.0

# 3) 离屏重新录制某个赛道的跟拍演示视频
MUJOCO_GL=egl .venv/bin/python -B tools/eval_dog78_all.py \
  --tasks Dog78-Race-ClearanceFrame --device cuda:0 --skip-eval --record-videos

# 4) 启动交互式播放查看任意模型（如高墙、平衡木、平地先验）
.venv/bin/python scripts/play.py Dog78-Race-BalanceBeam \
  --checkpoint-file checkpoints/dog78_race/01_balance_beam_v4/model_1500.pt --num-envs 1
.venv/bin/python scripts/play.py Dog78-Race-Flat \
  --checkpoint-file checkpoints/dog78_race/00_flat_v4/model_1500.pt --num-envs 1
```

### 2. 从零复现训练流程

```bash
# 第一阶段：训练平地轮腿先验 (1500 轮)
.venv/bin/python -B scripts/train.py Dog78-Race-Flat \
  --device cuda:0 --num-envs 2048 --max-iterations 1500 --save-interval 500 --run-name v4_scratch

# 第二阶段：从平地检查点热启动，训练 7 条切片赛道专项策略
.venv/bin/python -B tools/train_dog78_tracks.py \
  --tasks Dog78-Race-GapAssembly Dog78-Race-BrickBarkPit Dog78-Race-TireArray \
          Dog78-Race-ClearanceFrame Dog78-Race-BalanceBeam \
          Dog78-Race-SteppingStones Dog78-Race-HighWall \
  --device cuda:0 --num-envs 2048 --iterations 1800 --save-interval 300 \
  --checkpoint checkpoints/dog78_race/00_flat_v4/model_1500.pt --tag v4
```

> 注：`BalanceBeam`（`v4_bb_s7`）基于四肢靠中奖励经渐进课程微调达到 **92.5%** 严格全轮入桥通桥；如需直接对高难度赛道微调，可传入对应 `--checkpoint` 路径。

---

## 五、上游致谢与许可

- SuperMimic 与基础仓库架构：[`Lain-Ego0/sdog_supermimic`](https://github.com/Lain-Ego0/sdog_supermimic) / [`kkmjj0721/quadruped_supermimic`](https://github.com/kkmjj0721/quadruped_supermimic)
- 78dog 四足轮腿机器人模型与 V2 规则参考：[`NHK-DOT/78dog`](https://github.com/NHK-DOT/78dog)
- ROBOCON 2027 赛道原物件 MJCF 场景：[`xyls999/27rc-dog-race`](https://github.com/xyls999/27rc-dog-race)
