# 78dog × 27rc-dog-race SuperMimic 训练与推理说明（`v7`）

本文档详细记录本仓库中基于 **SuperMimic** 框架为 **NHK-DOT/78dog**（16 自由度四足轮腿机器人，原重 **`32.760 kg`**）在 **xyls999/27rc-dog-race** 原物件障碍赛道（含 **NHK-DOT/78dog** 最新 `165/70R13` **384 自由度弹性空心外胎**）上训练与验证得到的 **1+7 组 `v7` 最佳模型**、对应视频、物理约束细节、实测遥测及复现命令。

---

## 一、8 个最佳模型总览（`v7`：1 个平地先验 + 7 个分赛道专项模型）

每个模型目录均包含权重文件 `model_*.pt` 与其配套的 `task_config.json`。

| 编号 | 任务标识 (`task_id`) | 角色/障碍（`v7` 实测行为） | 本地模型路径 | 64 环境 × 40s 严格盲测 | 遥测（均值） | 演示视频 |
|---:|---|---|---|---|---|---|
| 00 | `Dog78-Race-Flat` | 平地先验（去抖平滑提升 **5×**） | `checkpoints/dog78_race/00_flat_v7/model_1000.pt` | `fails=0` | `vx=-0.052`, `\|dA\|=0.0094`, `col=0.000`, `max_gz=-0.960` | — |
| 01 | `Dog78-Race-BalanceBeam` | 独木桥（允许 ≤1 轮离桥，实测全活帧 4 轮在桥 `max_off_alive=0`） | `checkpoints/dog78_race/01_balance_beam_v7/model_1200.pt` | **99.2%** (`256 / 258`), `prog=3.935 m` | `vx=0.469`, `\|dA\|=0.0527`, `col=0.003`, `herr=0.40°`, `lane=0.007 m`, `max_gz=-0.959` | [`01_BalanceBeam.mp4`](../videos/dog78_race/01_BalanceBeam.mp4) |
| 02 | `Dog78-Race-HighWall` | 高墙（`32.76 kg` + `31.7/34.4 N·m` 两步平稳翻越 30 cm 墙） | `checkpoints/dog78_race/02_high_wall_v7/model_750.pt` | **100.0%** (`761 / 761`), `prog=2.305 m` | `vx=0.708`, `\|dA\|=0.1279`, `col=0.032`, `herr=0.88°`, `lane=0.015 m`, `max_gz=-0.921` | [`02_HighWall.mp4`](../videos/dog78_race/02_HighWall.mp4) |
| 03 | `Dog78-Race-SteppingStones` | 梅花桩（慢速逐桩稳步、双足以上支撑、零落地） | `checkpoints/dog78_race/03_stepping_stones_v7/model_600.pt` | **93.9%** (`123 / 131`), `prog=4.246 m` | `vx=0.282`, `\|dA\|=0.0833`, `col=0.022`, `herr=2.27°`, `lane=0.017 m`, `max_gz=-0.947` | [`03_SteppingStones.mp4`](../videos/dog78_race/03_SteppingStones.mp4) |
| 04 | `Dog78-Race-ClearanceFrame` | 限高门（低姿直线零左右摇摆钻杆通过） | `checkpoints/dog78_race/04_clearance_frame_v7/model_250.pt` | **100.0%** (`494 / 494`), `prog=2.206 m` | `vx=0.451`, `\|dA\|=0.0254`, `col=0.007`, `herr=0.88°`, `lane=0.013 m`, `max_gz=-0.980` | [`04_ClearanceFrame.mp4`](../videos/dog78_race/04_ClearanceFrame.mp4) |
| 05 | `Dog78-Race-GapAssembly` | 缺口跳台（黄台 90° 摆正后轻跳落回绿平台，`gap_gnd=0`） | `checkpoints/dog78_race/05_gap_assembly_v7/model_1050.pt` | **100.0%** (`193 / 193`), `prog=4.204 m` | `vx=0.379`, `\|dA\|=0.0595`, `col=0.002`, `gap_gnd=0`, `max_gz=-0.982` | [`05_GapAssembly.mp4`](../videos/dog78_race/05_GapAssembly.mp4) |
| 06 | `Dog78-Race-TireArray` | 轮胎阵（软接触训练 + **384-DoF 弹性轮胎闭环通关** `8.34s`） | `checkpoints/dog78_race/06_tire_array_v7/model_1400.pt` | **100.0%** (`230 / 230`), `prog=3.157 m` | `vx=0.316`, `\|dA\|=0.0887`, `col=0.018`, `herr=1.36°`, `lane=0.074 m`, `max_gz=-0.986` | [`06_TireArray.mp4`](../videos/dog78_race/06_TireArray.mp4) |
| 07 | `Dog78-Race-BrickBarkPit` | 碎砖木屑坑（沿用 `v6` 权重于 `32.76 kg` 实测慢爬过坑） | `checkpoints/dog78_race/07_brick_bark_pit_v7/model_1000.pt` | **100.0%** (`125 / 125`), `prog=3.864 m` | `vx=0.250`, `\|dA\|=0.1335`, `col=0.227`, `max_gz=-0.868` | [`07_BrickBarkPit.mp4`](../videos/dog78_race/07_BrickBarkPit.mp4) |

> 7 关综合统计：总计 **`2182 / 2192`** 回合通过（综合完成率 **99.54%**，**5 关 100.0%**，`BalanceBeam` **99.2%**，`timeouts = 0`）。所有盲测均启用物理域随机化（摩擦 `0.5~1.3`、质心偏移、编码器偏置 `±0.03 rad`、初始位姿随机扰动）。注：`GapAssembly` 遥测的整段平均航向误差 `5.84°` 含黄台 90° 转身窗口，不代表起跳偏角。

---

## 二、`v7` 核心物理与奖励变更

1. **恢复原始车轮质量 (`32.760 kg`)**：
   - 将 [`src/assets/robots/dog78/xmls/dog78.xml`](../src/assets/robots/dog78/xmls/dog78.xml) 四个轮子质量由 `1.1 kg` 恢复为原厂 **`2.1 kg`** 及原 `diaginertia`（`FL/RR: 0.00424952 0.00263331 0.00263239`, `FR/RL: 0.00424972 0.00263338 0.00263255`），整机回到 **`32.760 kg`**。
   - 保持 [`AsymmetricPdActuator`](../src/assets/robots/dog78/dog78_reference.py) 力矩硬限不变：启动/驱动 **`31.7 N·m`**、制动 **`34.4 N·m`**、轮毂 **`9.0 N·m`**。
2. **接入 `NHK-DOT/78dog` 弹性空心外胎（`165/70R13`，384 自由度）**：
   - 导出了完整的 [`src/assets/terrains/rc2027/xmls/tire_array_elastic.xml`](../src/assets/terrains/rc2027/xmls/tire_array_elastic.xml)（`nq=384, nv=384, ntendon=384, ngeom=769, nskin=8`）。
   - 在 GPU 并行训练（[`tracks.py`](../src/assets/terrains/rc2027/tracks.py)）中使用软接触等效参数（`solref=[0.032, 0.85]`, `solimp=[0.45, 0.92, 0.04, 0.5, 2.0]`, `friction=[0.8, 0.003, 0.0001]`, `priority=2`）。
   - 使用 [`tools/eval_elastic_384dof.py`](../tools/eval_elastic_384dof.py)（`dt=0.0005 s`, `decimation=40`, `50 Hz`, 实时 `mj_ray` 同步形变高度图）在**真实 384-DoF 弹性轮胎**上做闭环验证并录制 [`06_TireArray.mp4`](../videos/dog78_race/06_TireArray.mp4)：

| 检查点 | 弹性刚度/阻尼倍率 | 通关 | 用时 (s) | 最大压陷 (mm) | 均速 (m/s) | 平均航向误差 (°) | `max_gz` |
|---|---|---:|---:|---:|---:|---:|---:|
| `06_tire_array_v6/model_1050.pt` (28.76 kg 刚性训) | `1.0×` | 否 (卡住 `max_x=-0.467m`) | — | `31.10` | — | — | — |
| `06_tire_array_v7/model_1050.pt` | `1.0×` | 是 | `8.96` | `30.47` | `0.349` | `2.75°` | `-0.947` |
| `06_tire_array_v7/model_1050.pt` | `1.5×` | 是 | `15.18` | `26.27` | `0.206` | `4.93°` | `-0.961` |
| **`06_tire_array_v7/model_1400.pt`** (精选) | **`1.0×`** | **是** | **`8.34`** | **`32.75`** | **`0.377`** | **`2.41°`** | **`-0.923`** |
| `06_tire_array_v7/model_1400.pt` | `0.75×` | 否 (超时 `max_x=0.568m`) | `20.00` | `37.56` | `0.111` | `4.49°` | `-0.895` |
| `06_tire_array_v7/model_1400.pt` | `1.5×` | 否 (超时 `max_x=-0.741m`) | `20.00` | `19.12` | `0.030` | `9.63°` | `-0.936` |

3. **独木桥放宽与髋部力矩遥测**：
   - [`reference_task.py`](../src/tasks/locomotion/dog78_race/mdp/reference_task.py) 独木桥判定由「任意 1 轮离桥即死」改为 **`off_count >= 2` 立即判死**（允许任意时刻最多 1 轮离桥/落地）。
   - 32 环境 `off_count` 统计确认 `01_balance_beam_v7/model_1200.pt` **全活帧 `max_off_alive=0`（`dist={0: 7581, 1: 0, 2: 0, 3: 0, 4: 0}`）**；单环境 `RR_hip_joint` 力矩遥测（对比 `v6`）：
     - `v6 model_1200.pt`（`8.10 s`）：均值 `31.45 N·m`，`>22 N·m` 持续 `7.50 s`，峰值 `34.40 N·m`。
     - `v7 model_1200.pt`（`9.18 s`，重 `+4 kg`）：均值 `32.17 N·m`，`>22 N·m` 持续 `9.02 s`，峰值 `34.40 N·m`。
     - 说明在保留 `±0.18 rad` 髋限位且整机加重至 `32.760 kg` 的前提下，策略仍主动将四轮全收在 `0.40 m` 桥内，因此髋关节依旧顶在限位附近高负载运行；若真机需降髋部持续电流，后续可考虑适当放宽髋关节内收机械限位或主动利用单轮下放减载。
4. **降低抬腿与前进奖励、去抖、转弯/变动作降速与双通道持续磕碰惩罚**：
   - [`dog78_race_config.py`](../src/config/dog78/dog78_race_config.py)：`progress: 4.5→2.8`, `goal_bonus: 35→30`, `base_contact: -6→-8`, `leg_lift: 0.40→0.12`, `action_rate: -0.16→-0.22`, `dof_acc: -8e-6→-1.2e-5`。
   - [`commands.py`](../src/tasks/locomotion/dog78_race/mdp/commands.py)：转弯前向减速系数 `0.45→0.65`。
   - [`reference_rewards.py`](../src/tasks/locomotion/dog78_race/mdp/reference_rewards.py)：`tire_lift_mult` 在轮胎阵/梅花桩设为 `0.80`（其余 `0.25`）；新增 `action_change_surge_pen` 并收紧 `turn_surge_pen`（阈值 `0.18 m/s`, 权重 `8.0`）；`base_contact` 升级为双通道持续外力磕碰惩罚（非足部 `>20 N` 持续 `2.0×`；足轮忽略约 `80 N` 正常滚动载荷，仅惩罚冲击突变 `|ΔF|>100 N/step` 与持续过载 `>180 N`）；针对 `v7b` 三道难关补丁严格作用域化，不影响其余 5 条已通过赛道（高墙攀爬期与碎砖坑/梅花桩适当放松 `foot_bump_pen` 并加强 `HighWall`/`BrickBarkPit` 车道居中权重及 `SteppingStones` 跨缝抬腿奖励）。

---

## 三、常用命令

```bash
# 1) 静态零自碰撞与任务适配器校验
.venv/bin/python -B tools/verify_dog78_strict.py

# 2) 全 7 关 64 环境 × 40s 严格盲测
.venv/bin/python -B tools/eval_dog78_all.py --device cuda:0 --num-envs 64 --seconds 40.0

# 3) 完整 384-DoF 弹性轮胎闭环验证与录屏
MUJOCO_GL=egl .venv/bin/python -B tools/eval_elastic_384dof.py \
  --checkpoint checkpoints/dog78_race/06_tire_array_v7/model_1400.pt \
  --video-out videos/dog78_race/06_TireArray.mp4 --seconds 20.0

# 4) 交互式播放任意模型
.venv/bin/python scripts/play.py Dog78-Race-BalanceBeam \
  --checkpoint-file checkpoints/dog78_race/01_balance_beam_v7/model_1200.pt --num-envs 1
```

---

## 四、上游致谢与许可

- SuperMimic 与基础仓库架构：[`Lain-Ego0/sdog_supermimic`](https://github.com/Lain-Ego0/sdog_supermimic) / [`kkmjj0721/quadruped_supermimic`](https://github.com/kkmjj0721/quadruped_supermimic)
- 78dog 四足轮腿机器人模型与 384-DoF 弹性空心外胎：[`NHK-DOT/78dog`](https://github.com/NHK-DOT/78dog)
- ROBOCON 2027 赛道原物件 MJCF 场景：[`xyls999/27rc-dog-race`](https://github.com/xyls999/27rc-dog-race)
