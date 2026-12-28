<h1 align="center">UniSuperMimic</h1>

<h3 align="center">面向 UniLab 的 SuperMimic：作为库的 learner，以及 G1 参考应用</h3>

<p align="center">语言：简体中文 | <a href="README.md">English</a></p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.28480"><img src="https://img.shields.io/badge/paper-arXiv--2610.28480-red" alt="论文"></a>
  <a href="https://pypi.org/project/unisupermimic/"><img src="https://img.shields.io/pypi/v/unisupermimic" alt="PyPI 上的 unisupermimic"></a>
  <a href="https://pypi.org/project/unilab/"><img src="https://img.shields.io/pypi/v/unilab" alt="UniLab PyPI"></a>
  <a href="#结果"><img src="https://img.shields.io/badge/BONES--SEED-129%2C487%20clips-blue" alt="BONES-SEED：129,487 段动作"></a>
  <a href="#结果"><img src="https://img.shields.io/badge/%E5%8D%95%E5%8D%A1-%E7%BA%A615%20%E5%88%86%E9%92%9F-green" alt="单卡：约 15 分钟"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MITNC--1.0-red" alt="MITNC-1.0 许可"></a>
</p>

UniSuperMimic 由两部分组成，把 [SuperMimic](https://supermimic.github.io) 带到 **UniLab** 上：

- **`unisupermimic`**：可通过 pip 安装的库，内容是 learner 本身——一个可微世界模型、想象 rollout、critic 与策略，以及完整的训练循环（每次更新都以 CUDA 图重放、设备端统计、异步读取指标、检查点）。任何满足契约的任务都能在它上面训练；状态布局、可微奖励和目标由任务自己决定。库不导入 UniLab 的任何东西：别的框架的环境（mjlab 或你自己的仿真器）通过一个小适配器接入。
- **G1 参考应用**（`tasks`，发行版名 `unisupermimic-g1`）：Unitree G1 全身运动跟踪，支持 **mjwarp、MuJoCo 和 Motrix** 后端，包含覆盖 40 段 LAFAN1 与 129,487 段 BONES-SEED 紧凑动作库的数据管线，以及训练和确定性全库评估入口。它既是这个库的第一个使用者，也是它的验收用例。

### 特性亮点

- **大规模 BONES-SEED**：在同一个仓库内完成 129,487 段、4730 万帧动作库的下载、转换、过滤、打包、训练和确定性评估。
- **图捕获的固定形态 autoreset**：unilab 1.6.4 在 reset 间固定 body-packet 存储并发布调用方所有的 step 输出，reset 段因此以 CUDA 图重放运行——默认 8000 轮 BONES-SEED 配方在**单张 RTX 4090 上约 15 分钟**、**单张 RTX 5090 上约 14 分钟**完成训练，不含一次性编译（每种 GPU 各 3 seeds 均值：全库 norm_return 0.9313 与 0.9300、clip 成功率 99.8%）。
- **Joint Attention 策略**。G1 支持 MetaCircle AI 的 Joint token policy，通过联合注意力处理未来参考帧和历史观测帧。在单张 RTX 5090 上训练 4,000 轮（seed 0）用时 8.90 分钟，BONES-SEED 全库平均归一化回报为 0.9350。[SuperMimic Speedrun 原仓库](https://github.com/MetaCircleAI/supermimic-speedrun)
- **单卡高效**：mjwarp、MuJoCo 和 Motrix 三个后端都支持高效单卡工作流；图捕获 autoreset 链与 learner 侧 CUDA 图下，learner 吞吐在单张 RTX 4090 上约 8.8 it/s，在单张 RTX 5090 上约 9.7 it/s。物理改由主机 CPU 仿真时（MuJoCo 或 Motrix，Ryzen 9 9950X），同一配方在**单张 RTX 4090 上仍约 24 分钟**完成训练。
- **三种仿真后端**：策略和数据集配置不变，可在 mjwarp、MuJoCo、Motrix 之间切换。

<p align="center">
  <img src="docs/assets/time_comparison.png" alt="各 SuperMimic 项目的训练墙钟时间与报告的跟踪分数对比" width="95%">
</p>

<p align="center"><em>达到报告结果所需的训练墙钟时间（对数时间轴），右侧为各项目报告的跟踪分数。USM（MLP）的用时扣除了一次性编译，两条 mjwarp 成绩是 3 个 seed 的均值，CPU 仿真各行是单 seed 结果。USM（Joint Attention）展示每张 GPU 上单次训练的第 4,000 轮 checkpoint，用时包含训练循环内的编译。紫色行为 MetaCircle AI 在 H100 上训练 1,600 轮的公开纪录。历史 run 与消融存档见 <a href="docs/results_history.md">docs/results_history.md</a>（英文）。</em></p>

<p align="center">
  <img src="docs/assets/supermimic_comparison.gif" alt="SuperMimic 与参考动作对比" width="95%">
</p>

<p align="center"><em>实体机器人为 SuperMimic 策略，蓝色半透明机器人为参考动作。</em></p>

论文：[*SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model*](https://arxiv.org/abs/2610.28480)，Qiayuan Liao 等。

## 库

```bash
pip install unisupermimic                    # learner：torch、numpy 与 rich——不含仿真器，也不需要 UniLab
pip install "unisupermimic[tensorboard]"     # 再加上参考的训练日志 sink
```

任务只需提供两样东西，其余有才覆盖：

- **状态编解码器**：状态如何展平、取特征、做差分和积分（`FloatingBaseCodec` 覆盖任意浮基机器人，`num_joints=0` 即自由刚体；别的布局自带一个——单个张量、元组或映射均可）；
- **奖励**：在真实状态和想象状态上同样求值的任务奖励；
- 两者之外任务具备的 **MDP 头**——观测、目标、软终止、critic 特征、上下文、辅助张量——在 `MdpBase` 里都有默认值；
- **环境**：每一步在两个 `info` 键下发布 learner 的记录（`s`、`a`、`r`、`s1`、`done`，其余随意）；actor（策略网络）也可以替换。

库也提供基于深度图的 SuperVisualMimic actor 组件（`DepthEncoder`、`VisualTaskSpec` 和 `MultiEncoderAE`）。下游视觉任务提供相机观测、目标布局和环境适配器；G1 应用提供对应的任务侧 actor 工厂。

```python
from unisupermimic import (
    FloatingBaseCodec,
    RunConfig,
    SuperMimicConfig,
    SuperMimicLearner,
    SuperMimicLogger,
)
from unisupermimic.contracts import MdpBase


class TrackingMdp(MdpBase):  # 任务的可微头，定义在浮基状态上
    uses_previous_action = True

    def __init__(self):
        self.codec = FloatingBaseCodec(num_joints=29, structured=True)
        ...

    def reward(self, state, aux, action, previous_action): ...
    def soft_termination(self, state, aux): ...


# env：任意批量化张量环境（UniLab 的直接用；mjlab 或自己的经适配器），
#      发布 info["supermimic_state"] 与 info["supermimic"]
learner = SuperMimicLearner(env, SuperMimicConfig(horizon=32, pi_ema=0.995), "runs/track", seed=0)
learner.train(
    run=RunConfig(iterations=8000),
    sink=SuperMimicLogger(env_name="G1", num_envs=env.num_envs, log_dir="runs/track"),
)
policy = learner.pi_avg.module  # 部署用的（EMA）策略；codec 与 MDP 负责回放它
```

契约、配置和检查点格式见 [docs/library.md](docs/library.md)（英文）；`tasks` 下的 G1 应用是一份完整、带注释的示例。

## 仓库结构

```text
src/unisupermimic/                 # 库（PyPI：unisupermimic）
│   ├── config.py                  # SuperMimicConfig、RunConfig
│   ├── inference.py               # 观测历史与推理 actor
│   ├── contracts/                 # 任务注入的契约（汇总导出为 unisupermimic.contracts）
│   │   ├── schema.py              # 发布的记录、task spec、检查点契约校验
│   │   ├── codec.py               # StateCodec 协议与 FloatingBaseCodec
│   │   ├── geometry.py            # codec 用的批量旋转原语
│   │   ├── mdp.py                 # SuperMimicMdp：可微的任务头
│   │   └── env.py                 # actor 与环境协议（含 exams）
│   ├── models/                    # learner 的网络与优化器
│   │   ├── networks.py            # 世界模型、策略、critic、running normalization
│   │   ├── visual.py              # 深度编码器、视觉任务 slot 与共享 actor
│   │   └── optim.py               # MuonAdam
│   └── training/                  # learner 及其训练组件
│       ├── learner.py             # SuperMimicLearner：采集、更新、训练循环、检查点
│       ├── sink.py                # TrainingSink 协议与 IterationReport
│       ├── replay.py              # 常驻设备的 replay buffer
│       ├── graphs.py              # 显式 CUDA 图重放
│       └── logger.py              # SuperMimicLogger：Rich / TensorBoard / CSV sink
tests/                             # 库的测试（假任务、CUDA 图、检查点）
tasks/                           # G1 应用（发行版：unisupermimic-g1）
│   ├── src/unisupermimic_g1/
│   │   ├── env.py, mdp.py         # Manager-Based 环境、运动和 MDP terms
│   │   ├── evaluate.py, render.py # 确定性评估与渲染
│   │   ├── conf/supermimic/       # Hydra 配置
│   │   ├── scripts/train_supermimic.py
│   │   ├── data/boneseed.py       # BONES-SEED 下载/转换/过滤/打包命令行入口
│   │   ├── sim2sim.py             # 策略 I/O、网络形状和资产身份校验
│   │   └── assets/robots/g1/      # G1 MJCF；mesh/URDF 下载后不纳入 git
│   └── tests/                     # 应用测试（任务、环境、评估）
docs/                              # 库指南、结果曲线、GIF
tools/                             # 资产准备、检查点平均、绘图
CHANGELOG.md, LICENSE, LICENSES/, pyproject.toml, uv.lock, Makefile
```

## G1 参考应用

下面的应用在本仓库的检出目录中运行，`uv` 会把库和应用一起安装。

## 安装

环境：Linux、Python 3.11–3.13、[uv](https://docs.astral.sh/uv/)；mjwarp 训练需要 CUDA GPU。以下命令均在仓库根目录执行，`uv run` 按 `uv.lock` 同步项目、PyPI `unilab`、三种仿真后端和开发依赖。

```bash
uv run unisupermimic-train --help
```

依赖变更后运行 `uv lock`。

AMD ROCm 主机改用预生成的 ROCm lockfile 安装（同样的依赖钉版，torch 为
ROCm 构建）：

```bash
make sync-rocm
```

CUDA-only 后端（mjwarp）在 ROCm 上不可用，请使用 MuJoCo host-bridge 后端
训练（`task=g1_super_mimic/mujoco`）。`make sync-rocm` 会把
`pyproject.toml`/`uv.lock` 换成 ROCm 配置档，切回默认配置档用
`make sync-default`。维护者在依赖变更后用 `make lock-rocm` 重新生成
ROCm lockfile。

learner 的 CUDA 图重放在 ROCm 上同样默认开启（`algo.*` 开关跟随任意 CUDA
设备），并在 `unisupermimic.training.graphs` 里对 ROCm 7.2 运行时做了三项处理：
图在热身所用的流上捕获（ROCm 的 BLAS 库惰性分配按流的工作区，反向的 GEMM 在
autograd 线程上执行，否则会在捕获中分配）；一张图上一次回放未完成时不再重新
发射；超过 `ROCM_GRAPH_NODE_BUDGET`（16384 节点；默认配方最大的 policy 梯度图
约 1.4 万节点）的图回退为 eager 并告警。此前 learner 在 ROCm 上是纯 eager，
迭代的每个相位都在等主机。在一张 MI300X 上用默认配方、物理在主机 CPU 上跑，
learner 相位现在是 GPU 受限，稳态吞吐从约 2.7 提升到 4.7 it/s
（MuJoCo）、从 2.3 提升到 3.7 it/s（Motrix）；剩下的是这台机器
上 CPU 物理 `env.step` 的主机开销。

### 准备资产并选择数据集

LAFAN1 和 BONES-SEED 跟踪任务使用同一个 G1 机器人模型。**只需准备计划使用的数据集**；两个数据集互不依赖。

### 共享 G1 机器人资产

如果只使用 BONES-SEED，可以只准备机器人，不下载任何 LAFAN1 动作：

```bash
uv run unisupermimic-prepare robot
```

该命令会在 `tasks/src/unisupermimic_g1/assets/robots/g1/` 下准备无视觉任务 MJCF 和视觉 Parkour 的机器人/场景 MJCF。视觉任务从安装后的应用包中自动定位 MJCF，并复用共享网格目录。

### 选项 A：LAFAN1

适合默认的 40 段动作训练。以下命令会同时准备共享机器人和 LAFAN1/G1 动作，无需再单独运行 `robot`：

```bash
uv run unisupermimic-prepare dataset lafan1
```

数据源为 `lvhaidong/LAFAN1_Retargeting_Dataset`。完整动作集包含 40 段 CSV、264705 个源帧，每帧 36 列。

### 选项 B：BONES-SEED

适合大规模动作训练。数据集命令会先准备共享机器人资产，再运行 BONES-SEED 流程：

```bash
# 完整 BONES-SEED 流程：下载 -> 转换 -> 过滤 -> 打包
uv run unisupermimic-prepare dataset bones-seed --workers 16

# 已有原始 CSV 时，可断点续跑或单独执行各阶段
uv run unisupermimic-boneseed convert --workers 16
uv run unisupermimic-boneseed filter --workers 16
uv run unisupermimic-boneseed pack
```

该流程与 `SuperMimic-Reproduced` 一致：把 120 fps CSV 重采样为带 MuJoCo 正运动学结果的 50 Hz NPZ，执行名称与可行性过滤，再将保留的 clip 打包为 71 维 fp16 运动库。数据源是 Hugging Face `bones-studio/seed` 的 `g1.tar.gz`。

默认原始 CSV 目录为 `data/raw/bones_seed`，NPZ 与 manifest 目录为 `data/npz/bones_seed`，训练库输出为 `data/library/bones_seed_compact.pt`。转换会跳过已有 NPZ，`--overwrite` 可强制重建，`--limit` 可先做小规模试跑。参考全量结果约有 12.95 万段运动，fp16 库约 6.7 GB 并常驻训练设备，原始 CSV 和中间 NPZ 还需要额外磁盘空间。

mesh、URDF、动作文件、日志、checkpoint 和生成的数据集目录均被 `.gitignore` 排除；数据集许可证仍归各自所有者。

### PHP5 与 Parkour16

这两个视觉数据集命令会下载官方归档、校验文件大小和 SHA-256、安全解包 train/test clips、验证 clip 数量与地形 variants，并打包训练/测试动作库。归档名、Google Drive 来源和哈希来自上游[资产清单](https://github.com/SuperVisualMimic/SuperVisualMimic/blob/main/src/supervisualmimic/assets.toml)。

```bash
uv run unisupermimic-prepare dataset php5
uv run unisupermimic-prepare dataset parkour16
```

默认输出位于 `data/php5/` 或 `data/parkour16/`。可在命令后添加 `--data-root /path/to/data` 指定其他目录。

## 训练

以下命令从仓库根目录运行；使用 CUDA 时，把 `CUDA_VISIBLE_DEVICES` 改为实际空闲 GPU。LAFAN1 和 BONES-SEED 跟踪任务都使用 `unisupermimic-train`，通过运动文件配置选择数据集。

### 使用 LAFAN1 训练

LAFAN1 是默认数据集，无需覆盖运动文件：

```bash
# mjwarp、4096 个并行环境、8000 iterations
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-train \
  training.log_dir=runs/supermimic_mjwarp_001

# 从该 LAFAN1 run 的 last.pt 续训到 16000 iterations
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-train \
  algo.resume=true \
  algo.load_run=runs/supermimic_mjwarp_001 \
  algo.checkpoint=last.pt \
  algo.iterations=16000
```

### 使用 BONES-SEED 训练

生成紧凑运动库后，通过 `env.commands.motion.motion_files` 显式选择它。该参数会替换默认的 LAFAN1 列表，而不是把两个数据集合并：

```bash
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-train \
  'env.commands.motion.motion_files=[data/library/bones_seed_compact.pt]' \
  training.log_dir=runs/supermimic_boneseed_001

# 使用相同的数据集配置续训 BONES-SEED run
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-train \
  'env.commands.motion.motion_files=[data/library/bones_seed_compact.pt]' \
  algo.resume=true \
  algo.load_run=runs/supermimic_boneseed_001 \
  algo.checkpoint=last.pt \
  algo.iterations=16000
```

带引号的 Hydra 列表里是一个运动库文件，不代表只有一段动作；实际 clip 信息从库中读取。通过 `unisupermimic-train` 续训或评估 BONES-SEED run 时，也要保留这个数据集覆盖参数。

### 使用视觉 Parkour 训练

视觉任务使用相同的 Hydra 训练入口和 run 控制。默认数据集为 Parkour16：

```bash
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-train \
  task=g1_super_mimic/mjwarp_visual \
  algo.iterations=90001 \
  training.log_dir=runs/visual_parkour_001

# 续训到新的总轮数
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-train \
  task=g1_super_mimic/mjwarp_visual \
  algo.resume=true \
  algo.load_run=runs/visual_parkour_001 \
  algo.checkpoint=last.pt \
  algo.iterations=160000
```

使用 PHP5 时，同时选择打包动作库和对应地形 split：

```bash
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-train \
  task=g1_super_mimic/mjwarp_visual \
  'env.commands.motion.motion_files=[data/php5/php_g1_train.pt]' \
  env.commands.motion.terrain_dir=data/php5/php_g1_npz_split/train \
  algo.iterations=20001 \
  training.log_dir=runs/visual_php5_001
```


### 在 BONES-SEED 上训练 Joint Attention

准备好 G1 资产和紧凑动作库 `data/library/bones_seed_compact.pt` 后，在仓库根目录运行以下命令。

```bash
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-train joint-attention
```

该配置使用 4,096 个 mjwarp 环境，默认训练 4,000 轮，每 2,000 轮保存一个 checkpoint。要跑 8,000 轮的实验，在命令末尾加上 `algo.iterations=8000`。

### 后端与其他选项

后端选择与数据集选择相互独立。以下示例使用默认 LAFAN1；如需 BONES-SEED，在命令中加上面的运动文件覆盖参数即可：

```bash
# 通过 task owner 选择 MuJoCo
uv run unisupermimic-train \
  task=g1_super_mimic/mujoco \
  training.log_dir=runs/supermimic_mujoco_001

# 通过 task owner 选择 Motrix
uv run unisupermimic-train \
  task=g1_super_mimic/motrix \
  training.log_dir=runs/supermimic_motrix_001
```

续训或评估 MuJoCo、Motrix run 时，使用与训练相同的 `task=g1_super_mimic/<backend>` 覆盖。三个后端使用相同的摩擦、质心和关节偏置域随机化。其他配置覆盖使用 Hydra 语法，例如快速 smoke 可覆盖 `algo.num_envs`、`algo.iterations`、`algo.wm_hidden`、`algo.policy_hidden` 和 `algo.compile=false`。默认完整配置见 `tasks/src/unisupermimic_g1/conf/supermimic/config.yaml`。

默认优化器仍为 Adam。如需对 policy 和 world model 的隐藏层权重矩阵启用 Muon（输入/输出层、向量参数、normalizer 与 critic 仍使用 Adam），添加：

```bash
algo.pi_opt=muon algo.wm_opt=muon
```

Muon 使用 `match_rms_adamw` 缩放，因此沿用现有 `algo.lr` 和余弦学习率调度。两个选项也可以单独启用。

## 评估

评估从每段动作的首帧开始，关闭观测/动作噪声，并跑完整个 clip。已结束的环境会被回收给待评估动作；调度器优先启动较长 clip，避免固定 batch 出现长空闲尾巴。独立评估器默认最多使用 16,384 个并行环境，可用 `unisupermimic-eval --num_envs N` 适配较小 GPU。严格 sim2sim 校验会在环境构造前检查策略 I/O、网络形状、运动库和 MJCF 身份。

视觉 checkpoint 使用同一个评估命令和参数。评估器会从 run 配置选择测试 split，并根据 checkpoint 的模型规格恢复视觉 actor；`--mode` 选择 clock 或 commander rollout：

```bash
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-eval \
  --backend mjwarp \
  --ckpt runs/visual_php5_001/ckpt_020001.pt \
  --mode clock

CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-eval \
  --backend mjwarp \
  --run_dir runs/visual_parkour_001 \
  --mode commander
```

`--video_clip` 可填评估 JSON 的 `per_clip` 键名或 test split 的 0-based 索引。省略 `--video_output` 时，MP4 默认保存在对应 run 目录，命名为 `<run目录名>_<mode>_<video_clip>.mp4`；也可以用 `--video_output` 指定其他路径：

```bash
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-eval \
  --backend mjwarp \
  --run_dir runs/visual_parkour_001 \
  --mode clock \
  --video_clip 0
```

独立评估和视频导出入口支持 `--backend mjwarp`、`--backend mujoco`、`--backend motrix`，默认为 mjwarp：

```bash
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-eval \
  --backend mjwarp \
  --ckpt runs/supermimic_mjwarp_001/ckpt_012000.pt
```

### Viser 批量渲染

直接评估 checkpoint 时添加 `--viser`，即可在浏览器中同时查看多个确定性回放。该功能复用 UniLab 的 Viser 渲染器，无需本地显示器或 `MUJOCO_GL`：

```bash
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-eval \
  --backend mjwarp \
  --ckpt runs/supermimic_mjwarp_001/ckpt_012000.pt \
  --viser \
  --viser_max_envs 16 \
  --viser_port 8080
```

评估器会读取 checkpoint 所在目录的 `run_config.json`，复用其中记录的动作库，无需额外传入动作文件覆盖。上面的示例使用该 run 的 LAFAN1 动作库。若要渲染 BONES-SEED，改为选择 BONES-SEED checkpoint 即可；其 run 配置会自动选择 `data/library/bones_seed_compact.pt`：

```bash
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-eval \
  --backend mjwarp \
  --ckpt runs/supermimic_boneseed_001/ckpt_012000.pt \
  --viser \
  --viser_max_envs 16
```

如果 `run_config.json` 不存在，评估器回退到默认 LAFAN1 动作库。

打开 <http://localhost:8080>。**Controls** 面板可切换批量网格和单环境视图，并提供暂停、单步及变速控制。Viser 模式默认最多创建 16 个仿真环境；使用 `--num_envs N` 调整实际并行 batch 大小，使用 `--viser_max_envs N` 限制网格中显示的环境数。已结束的环境会装载待播放 clip，动作库全部播放完后循环回放各自分配的 clip。其他选项包括 `--render_spacing`、`--viser_display single`、`--viser_env_idx`、`--start_paused` 和 `--speed`。在终端按 Ctrl+C 停止服务。

视觉跑酷评估的 Viser 模式固定播放一个 test clip，`--viser_clip` 接受评估片段名或 0-based 索引，默认播放第 0 个片段：

```bash
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-eval \
  --backend mjwarp \
  --run_dir runs/visual_php5_001 \
  --mode clock \
  --viser \
  --viser_clip 0 \
  --viser_port 8080
```

该模式使用单个环境并在片段结束后从头循环。Controls 面板可用 **Previous Clip** 和 **Next Clip** 切换片段，也可暂停、单步和调整播放速度。

对于远程 GPU 服务器，先执行 `ssh -L 8080:localhost:8080 <server>` 转发端口，再打开浏览器。Viser 用于交互式查看，不会写出 MP4；如需视频文件，请使用下面的视频导出入口。

## 视频导出

以下命令从 checkpoint 连续采样 `jumps1_subject1`，截取第 6–14 秒的跳跃片段，生成 25 fps 的参考动作对比 MP4：

```bash
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl uv run unisupermimic-video \
  --backend mjwarp \
  --ckpt runs/supermimic_mjwarp_001/ckpt_012000.pt \
  --clip jumps1_subject1 \
  --start 6 \
  --seconds 8 \
  --output docs/assets/supermimic_comparison.mp4
```

默认将参考动作的 root XY 对齐策略，便于观察全身跟踪；传入 `--global-ghost` 可保留参考动作的全局位移。

## 结果

历史结果表与消融（LAFAN1、12000 轮 BONES-SEED、EMA/no-sync、Muon 以及开图前的默认配方）存档于 [docs/results_history.md](docs/results_history.md)（英文）。

默认配方通过单一开关 `env.autoreset_cuda_graph` 启用 unilab 1.6.4 的固定形态 autoreset 全链：masked autoreset、持久 step 载体、延迟有限值校验，以及叠加在任务侧固定地址状态发布载体之上的 reset 段 CUDA 图捕获。确定性评估保持逐行 reset 生命周期，评估契约不变。在 CUDA 设备（NVIDIA CUDA 或 ROCm）上，learner 自己的固定形态计算同样默认以 CUDA 图重放：critic 循环与 world model、policy 的梯度步（`algo.critic_update`、`algo.wm_graph`、`algo.policy_graph`），它们的优化器步（`algo.optimizer_graph`），以及 collect 每步里 learner 在 `env.step` 前后自己的计算（`algo.collect_graph`）。每次重放都与 eager 计算逐位相同；各开关在其它设备上走 eager 路径。

每种 GPU 各三个 seed（mjwarp、4096 环境、每个 seed 一张 RTX 4090 或一张 RTX 5090、完整 129,487 段库）；16,384 环境从首帧起无噪声的确定性全库评估。失败段指回放在片段结束前硬终止（摔倒）——即 SuperMimic 家族协议。以下数字为 3 seeds 均值。训练时间是 8000 轮的 learner 墙钟时间去掉一次性编译：首轮 `torch.compile` 的停顿（这几次 run 中为 5–12 秒，取决于编译缓存）被扣除，因此该数字不受缓存冷热影响。

| 默认配方（8000 轮） | GPU | norm return | 帧加权 | 失败段 | 成功率 | 训练时间（不含一次性编译） |
|---|---|---:|---:|---:|---:|---:|
| `env.autoreset_cuda_graph` + learner CUDA 图 | 1× RTX 4090 | **0.9313** | **0.9270** | **230** | **99.82%** | **15.1 分钟** |
| `env.autoreset_cuda_graph` + learner CUDA 图 | 1× RTX 5090 | **0.9300** | **0.9258** | **213** | **99.84%** | **13.8 分钟** |

稳态 learner 吞吐在单张 RTX 4090 上约 8.8 it/s，在单张 RTX 5090 上约 9.7 it/s（第 1000–8000 轮）。RTX 5090 所在主机（Xeon Platinum 8380）的单核速度约为 RTX 4090 主机（Ryzen 9 9950X）的三分之一；有 learner 侧 CUDA 图之后，两台机器上 host 每迭代剩余的工作量都少于 GPU 的时间，迭代时间由 GPU 决定。

![训练曲线（3 seeds 逐迭代均值，RTX 4090 与 RTX 5090）](docs/assets/graph8k_curves.png)

同一默认配方也可以把物理放在主机 CPU 上：`task=g1_super_mimic/mujoco` 和 `task=g1_super_mimic/motrix` 用 CPU 上的 MuJoCo 或 Motrix 推进 4096 个环境，env 张量和 learner 仍在 GPU 上，因此上面的 learner 侧 CUDA 图保持开启。每行为单 seed，一张 RTX 4090、Ryzen 9 9950X 主机，或一张 MI300X（ROCm）、Xeon 8568Y+ 主机；评估方式与时间口径同上：

| 默认配方（8000 轮） | 物理 | GPU | norm return | 帧加权 | 失败段 | 成功率 | 训练时间（不含一次性编译） |
|---|---|---|---:|---:|---:|---:|---:|
| `task=g1_super_mimic/mujoco` | MuJoCo（CPU） | 1× RTX 4090 | **0.9314** | **0.9271** | **195** | **99.85%** | **24.7 分钟** |
| `task=g1_super_mimic/mujoco` | MuJoCo（CPU） | 1× MI300X | **0.9307** | **0.9263** | **209** | **99.84%** | **28.5 分钟** |
| `task=g1_super_mimic/motrix` | Motrix（CPU） | 1× RTX 4090 | **0.9303** | **0.9260** | **266** | **99.79%** | **23.4 分钟** |
| `task=g1_super_mimic/motrix` | Motrix（CPU） | 1× MI300X | **0.9321** | **0.9278** | **255** | **99.80%** | **36.0 分钟** |

稳态吞吐在 RTX 4090 上约 5.4 it/s（MuJoCo）和 5.7 it/s（Motrix），GPU 约有一半时间在忙；在 MI300X 上约 4.7 和 3.7 it/s（那台主机的瓶颈见“安装”一节的 ROCm 说明）。上方对比图还列有这两个后端在 M5 Ultra 上的单 seed 结果，测于 #72 和 #74 之前的 main。

### Joint Attention 在 BONES-SEED 上的表现

每组训练的 learner seed 均为 0，每个 checkpoint 都从首帧开始评估全部 129,487 段动作。在 RTX 4090 上训练 8,000 轮后，Joint Attention 的失败段数从 MLP 的 235 段降到 177 段，训练多用约 3 分钟。

| 策略 | GPU | 训练轮数 | 平均归一化回报 | 失败段数 | 训练用时（分钟） |
|---|---|---:|---:|---:|---:|
| MLP | RTX 4090 | 8,000 | 0.9300 | 235 | 16.96 |
| Joint Attention | RTX 4090 | 4,000 | 0.9353 | 319 | 10.23 |
| Joint Attention | RTX 5090 | 4,000 | 0.9350 | 237 | 8.90 |
| Joint Attention | RTX 4090 | 8,000 | 0.9453 | 177 | 20.12 |
| Joint Attention | RTX 5090 | 8,000 | 0.9455 | 180 | 17.46 |

训练用时取 learner 的累计墙钟时间，包含训练循环内的编译开销，评估单独计时。RTX 5090 这次训练复用了此前的编译缓存。

## 测试

```bash
make check       # ruff、mypy、pyright（库与应用）
make test        # 当前可用设备上的单元测试；CUDA 图测试需要 NVIDIA GPU
make test-all    # 另含生产后端测试（mjwarp、MuJoCo、Motrix）
make check-docstrings   # 库的 docstring 门槛
uv run tools/prepare_supermimic_assets.py --validate-only
```

## License

仓库代码以 [MITNC-1.0](LICENSE)（MIT + NO CLAUDE）发布，版权所有 2026 UniLab Team。实现参考了 `supermimic_vibed` 中的 SuperMimic 参考代码，BONES-SEED 数据管线改编自 SuperMimic-Reproduced，训练 logger 改编自 UniLab 的日志模块（Apache-2.0）；它们的许可与原始版权声明保留在 `LICENSES/`。Muon 优化器的 Newton-Schulz 正交化与学习率调整沿用 PyTorch（BSD-3-Clause；`LICENSES/BSD-3-PyTorch.txt`）。UniLab 与 UniSim 是独立的上游项目（各自保留许可）；MuJoCo/mjwarp、MotrixSim 及数据集保留各自的上游许可。本仓库不对这些外部依赖或下载的资产重新授权。
