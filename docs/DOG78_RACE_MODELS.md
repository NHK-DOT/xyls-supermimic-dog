# 78dog × 27rc-dog-race SuperMimic 训练与推理说明

本文档详细记录本仓库中基于 **SuperMimic** 框架（可微世界模型 + PPO 策略）为 **NHK-DOT/78dog**（16 自由度四足轮腿机器人）在 **xyls999/27rc-dog-race** 原物件障碍赛道（ROBOCON 2027 赛规）上训练得到的 **1+7 组最佳模型**、对应视频、物理约束细节、训练流程、推理/评测方法及配置文件说明。

---

## 一、8 个最佳模型总览（1 个平地先验 + 7 个分赛道专项模型）

每个模型目录均包含权重文件 `model_*.pt` 与其配套的 `task_config.json`（推理播放与导出时会自动读取同目录下的 `task_config.json`）。

| 编号 | 任务标识 (`task_id`) | 角色/障碍（`v6` 严格实测行为） | 本地模型路径 | 64 环境 × 40s 严格盲测表现 | 对应演示视频 |
|---:|---|---|---|---|---|
| 00 | `Dog78-Race-Flat` | 平地自然轮腿先验（强平滑去抖，`|dA|=0.0486`） | `checkpoints/dog78_race/00_flat_v6/model_1000.pt` | `vx=0.055 m/s`, `|w|=3.77`, `|dA|=0.0486`, `fails=0` | — |
| 01 | `Dog78-Race-BalanceBeam` | 独木桥（严苛四轮全在 `\|y\|<=0.200m, z∈[0.148,0.198]`，稳步居中过桥） | `checkpoints/dog78_race/01_balance_beam_v6/model_1200.pt` | **89.1%** (`278 / 312`), `mean_prog=3.818 m` | [`videos/dog78_race/01_BalanceBeam.mp4`](../videos/dog78_race/01_BalanceBeam.mp4) |
| 02 | `Dog78-Race-HighWall` | 高墙（保留 `v5` 最佳：`31.7/34.4 N·m` 限幅 + 减重 4 kg 二段翻越） | `checkpoints/dog78_race/02_high_wall_v5/model_1400.pt` | **99.7%** (`2003 / 2009`), `mean_prog=2.322 m` | [`videos/dog78_race/02_HighWall.mp4`](../videos/dog78_race/02_HighWall.mp4) |
| 03 | `Dog78-Race-SteppingStones` | 梅花桩（慢速一步步踏桩 `vx=0.317 m/s`, `\|w\|=3.97`, 保持双足以上支撑零飞越） | `checkpoints/dog78_race/03_stepping_stones_v6/model_1200.pt` | **100.0%** (`137 / 137`), `mean_prog=4.352 m`, `col=0.030` | [`videos/dog78_race/03_SteppingStones.mp4`](../videos/dog78_race/03_SteppingStones.mp4) |
| 04 | `Dog78-Race-ClearanceFrame` | 限高门（正面直线零摆动钻杆 `herr=0.55°`, `lane=0.009m`, 出杆复立 `end_h=0.244m`） | `checkpoints/dog78_race/04_clearance_frame_v6/model_200.pt` | **100.0%** (`345 / 345`), `mean_prog=2.203 m` | [`videos/dog78_race/04_ClearanceFrame.mp4`](../videos/dog78_race/04_ClearanceFrame.mp4) |
| 05 | `Dog78-Race-GapAssembly` | 缺口跳台（对正 `1.3°` 后受控跃至绿平台，`vx=0.431`, `col=0.004`, 零触沟底） | `checkpoints/dog78_race/05_gap_assembly_v6/model_1400.pt` | **100.0%** (`246 / 246`), `mean_prog=4.202 m`, `gap_gnd=0` | [`videos/dog78_race/05_GapAssembly.mp4`](../videos/dog78_race/05_GapAssembly.mp4) |
| 06 | `Dog78-Race-TireArray` | 轮胎阵（中线禁绕 `lane<=0.18m`, 高抬腿步跨过 `vx=0.347 m/s`, `herr=0.79°`） | `checkpoints/dog78_race/06_tire_array_v6/model_1050.pt` | **98.8%** (`253 / 256`), `mean_prog=3.154 m`, `col=0.014` | [`videos/dog78_race/06_TireArray.mp4`](../videos/dog78_race/06_TireArray.mp4) |
| 07 | `Dog78-Race-BrickBarkPit` | 碎砖木屑坑（慢爬过坑 `vx=0.268 m/s`, `max_gz=-0.941`, 全程平直） | `checkpoints/dog78_race/07_brick_bark_pit_v6/model_1000.pt` | **100.0%** (`157 / 157`), `mean_prog=3.861 m`, `col=0.146` | [`videos/dog78_race/07_BrickBarkPit.mp4`](../videos/dog78_race/07_BrickBarkPit.mp4) |

> 7 关综合统计：总计 **`3419 / 3462`** 回合通过（综合通过率 **98.8%**，**4 关达到 100.0%**，`timeouts = 0`）。所有盲测均启用物理域随机化（摩擦 `0.5~1.3`、质心偏移、编码器偏置 `±0.03 rad`、初始位姿随机扰动）。

---

## 二、真机对齐与防作弊关键约束（物理/规则）

1. **关节机械限位与自碰撞**（[`tools/build_dog78_asset.py`](../tools/build_dog78_asset.py)、[`src/assets/robots/dog78/xmls/dog78.xml`](../src/assets/robots/dog78/xmls/dog78.xml)、[`src/assets/robots/dog78/dog78_reference.py`](../src/assets/robots/dog78/dog78_reference.py)）：
   - `hip` 限定为左 `[-0.18, 0.75]` / 右 `[-0.75, 0.18]`（允许在独木桥微幅内收使四轮落入 `0.40 m` 桥宽，同时严禁髋部大角度外翻劈叉）；
   - `thigh` 限定为前 `[-0.35, 2.15]` / 后 `[-2.15, 0.35]`；`calf` 限定为前 `[-3.10, -0.50]` / 后 `[0.50, 3.10]`，开启自碰撞（`conaffinity=1`）并调高软限位因子 `soft_joint_pos_limit_factor=0.96`。
2. **禁止绕路、防倾覆平衡与全非足部碰撞约束**（[`src/assets/terrains/rc2027/tracks.py`](../src/assets/terrains/rc2027/tracks.py)、[`src/tasks/locomotion/dog78_race/dog78_race_env_cfg.py`](../src/tasks/locomotion/dog78_race/dog78_race_env_cfg.py)）：
   - 收紧各切片赛道 `lane_half_width`（`balance_beam=0.22`, `high_wall=0.22`, `gap_assembly=0.24`, `clearance_frame=0.28`, `stepping_stones=0.30`, `brick_bark_pit=0.30`, `tire_array=0.34`）；
   - 将全地形倾角截断收紧至 `max_tilt_gravity_z = -0.78`（仅高墙攀爬与跳台腾空窗口放宽至 `-0.60`），完赛判定要求机身直立（`gravity_z < -0.90`）、高度达标（`base_h >= 0.17 m`）且至少双轮有效接触；
   - 在 `v5`/`v6` 版中持续深化物理对齐、降碰撞与稳步控制升级：
     - **非对称电机力矩与轮胎减重**：[`AsymmetricPdActuator`](../src/assets/robots/dog78/dog78_reference.py) 在 200Hz 物理子步中按速度符号区分做功/制动，**启动/同向驱动硬限 `31.7 N·m`、反向制动硬限 `34.4 N·m`**（轮毂保持 `9.0 N·m`）；同时将 [`dog78.xml`](../src/assets/robots/dog78/xmls/dog78.xml) 与 URDF 四只轮胎质量由 **`2.1 kg` 减至 `1.1 kg`**（整机减重 `4 kg` 并等比缩放惯量），大幅消除末端重锤反震；
     - **`v6` 慢稳步态与降碰撞/减突变重塑**：除 `HighWall` 保留 `v5` 两步翻越佳作外，其余全局将推进与速度追求下调至目标巡航区间并强化碰撞/突变惩罚（`progress=4.5`, `goal_bonus=35.0`, 紧致 `tracking_lin_vel=5.0`, `overspeed=-12.0`, `base_contact=-6.0`, `action_rate=-0.16`, `dof_acc=-8e-6`, `ang_vel_xy=-0.60`, 新增线加速度平方惩罚 `lin_acc_sq`），配合转弯限速降加速（`max_yaw_rate=0.75`, `commands.py` 随转向角降低 `vx_b` 至多 `45%` 及 `turn_surge_pen`）；
     - **梅花桩（`SteppingStones`）、轮胎阵（`TireArray`）、限高门（`ClearanceFrame`）与碎砖坑（`BrickBarkPit`）专精规则**：梅花桩限制至少双足支撑（`low_support_stones`）并开启 `stones_wheel_governor_enabled=True` 彻底消除飞越（实测 **100.0%**, `vx=0.317`）；轮胎阵将车道半宽收紧至 `0.18 m` 且设偏航熔断 `tire_yaw_fail`（`|heading_err|>0.26 rad`）禁止绕路并高奖抬腿（`tire_lift_mult=2.2`, 实测 **98.8%**, `herr=0.79°`）；限高门加密 `0.05 m` 头顶扫描采样并加严 `clearance_sway_fail` + 中心直线奖励（**100.0%**, `herr=0.55°`, `lane=0.009m`）；碎砖坑释放 `pit_wheel_governor_enabled=False` 避免砖阶轮阻并设定 `0.28~0.36 m/s` 慢爬（**100.0%**, `vx=0.268`）；
     - **缺口跳台（`GapAssembly`）严苛新规**：[`reference_task.py`](../src/tasks/locomotion/dog78_race/mdp/reference_task.py) 维持 `gap_ground_fail`（`prog ∈ (2.26, 3.35) & z < 0.24` 触地判死），黄台摆正 `±8°` 且 `<0.10 m` 后受控起跳落回楼梯平台（实测 **100.0%**, 对正角 **`1.3°`**, **`col=0.004`**, **`gap_gnd=0`**）。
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
.venv/bin/python -B tools/eval_dog78_all.py --device cuda:0 --num-envs 64 --seconds 40.0

# 3) 离屏重新录制某个赛道的跟拍演示视频
MUJOCO_GL=egl .venv/bin/python -B tools/eval_dog78_all.py \
  --tasks Dog78-Race-ClearanceFrame --device cuda:0 --skip-eval --record-videos

# 4) 启动交互式播放查看任意模型（如高墙、平衡木、平地先验）
.venv/bin/python scripts/play.py Dog78-Race-BalanceBeam \
  --checkpoint-file checkpoints/dog78_race/01_balance_beam_v6/model_1200.pt --num-envs 1
.venv/bin/python scripts/play.py Dog78-Race-Flat \
  --checkpoint-file checkpoints/dog78_race/00_flat_v6/model_1000.pt --num-envs 1
```

### 2. 从零复现训练流程

```bash
# 第一阶段：训练平地轮腿先验 (1000 轮)
.venv/bin/python -B scripts/train.py Dog78-Race-Flat \
  --device cuda:0 --num-envs 2048 --max-iterations 1000 --save-interval 500 --run-name v6_flat

# 第二阶段：从平地检查点热启动，训练 7 条切片赛道专项策略
.venv/bin/python -B tools/train_dog78_tracks.py \
  --tasks Dog78-Race-GapAssembly Dog78-Race-BrickBarkPit Dog78-Race-TireArray \
          Dog78-Race-ClearanceFrame Dog78-Race-BalanceBeam \
          Dog78-Race-SteppingStones Dog78-Race-HighWall \
  --device cuda:0 --num-envs 2048 --iterations 1500 --save-interval 500 \
  --checkpoint checkpoints/dog78_race/00_flat_v6/model_1000.pt --tag v6
```

> 注：`BalanceBeam`（`v4_bb_s7`）基于四肢靠中奖励经渐进课程微调达到 **92.5%** 严格全轮入桥通桥；如需直接对高难度赛道微调，可传入对应 `--checkpoint` 路径。

---

## 五、上游致谢与许可

- SuperMimic 与基础仓库架构：[`Lain-Ego0/sdog_supermimic`](https://github.com/Lain-Ego0/sdog_supermimic) / [`kkmjj0721/quadruped_supermimic`](https://github.com/kkmjj0721/quadruped_supermimic)
- 78dog 四足轮腿机器人模型与 V2 规则参考：[`NHK-DOT/78dog`](https://github.com/NHK-DOT/78dog)
- ROBOCON 2027 赛道原物件 MJCF 场景：[`xyls999/27rc-dog-race`](https://github.com/xyls999/27rc-dog-race)
