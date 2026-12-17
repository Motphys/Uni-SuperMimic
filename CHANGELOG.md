# Changelog / 变更日志

UniSuperMimic follows [Semantic Versioning](https://semver.org/). Every user-visible change lands under `Unreleased` with an English entry followed by its Chinese translation; release maintainers rename the section at release time.
UniSuperMimic 遵循[语义化版本](https://semver.org/)。每项用户可见的变更先记录在 `Unreleased` 下（英文在前、中文在后），发版时由维护者改写为版本号。

## Unreleased

### Added / 新增

- Add the SuperVisualMimic G1 application on UniLab's mjwarp backend: Parkour16/PHP5 motion packs, joint motion/depth policies with a shared decoder and latent alignment, terrain-aware world-model features, delayed UniRay depth, and held-out obstacle-crossing evaluation. Custom actors can expose per-row `auxiliary_loss()` and `auxiliary_stats()` hooks without changing existing actor behavior.
  在 UniLab mjwarp 后端加入 SuperVisualMimic G1 应用：Parkour16/PHP5 运动数据包、共享 decoder 与 latent alignment 的运动/深度联合策略、地形感知世界模型输入、UniRay 延迟深度观测，以及 held-out 障碍穿越评估。自定义 actor 可提供逐行 `auxiliary_loss()` 和 `auxiliary_stats()` hook，既有 actor 行为不变。

### Changed / 变更

- Upgrade the G1 application to UniLab 1.7.0 and the MuJoCo/mjwarp 4.1 runtime line. UniRay 0.3.0 and UniSim 2.11.1 resolve through a pinned public UniRay integration commit, including calibrated-depth BVH reuse and mocap tensor reset support.
  G1 应用升级到 UniLab 1.7.0 和 MuJoCo/mjwarp 4.1 运行时。UniRay 0.3.0 与 UniSim 2.11.1 通过固定的公开 UniRay 集成提交解析，包含深度渲染 BVH 复用与 mocap tensor reset 支持。

## 0.2.0 (2026-12-09)

### Changed / 变更

- Republishes the 0.1.5 codebase as 0.2.0; no functional changes. `unisupermimic-g1` is now fully releasable from the GitHub Actions trusted publisher.
  将 0.1.5 代码以 0.2.0 重新发布，无功能变更。`unisupermimic-g1` 现已接入 GitHub Actions trusted publisher，可完全由 CI 发布。

## 0.1.5 (2026-12-09)

### Added / 新增

- Release builds and checks now include the `unisupermimic-g1` wheel and sdist alongside the core library, including its Hydra configuration, MJCF models, `mjwarp` extra and console entry points. Future tagged releases publish both packages to PyPI and attach both to the GitHub Release.
  发布构建与检查现在同时包含 `unisupermimic-g1` 和核心库的 wheel 与 sdist，覆盖 G1 的 Hydra 配置、MJCF 模型、`mjwarp` extra 和命令行入口。后续 tag 发布会将两个包一起发布到 PyPI，并附加到同一个 GitHub Release。

### Changed / 变更

- The G1 application is now a sibling uv project under `tasks/`, using the standard `tasks/src/unisupermimic_g1` package layout without duplicated project, task and module directories.
  G1 应用现在是位于 `tasks/` 的独立 uv 项目，采用标准的 `tasks/src/unisupermimic_g1` 包布局，不再重复嵌套项目、任务和模块目录。

### Fixed / 修复

- The default G1 scene and robot model paths resolve to the installed application package instead of requiring a repository checkout; custom model paths and external motion assets are unchanged.
  G1 默认场景和机器人模型路径现在解析到已安装的应用包，不再要求仓库 checkout；自定义模型路径和外部运动资产保持不变。
- Replace Joint-specific configuration branches with named policy architectures. MLP and Joint use the same `model_spec`, factory, checkpoint, sim2sim and evaluation path as downstream candidates. Full checkpoints save RNG for every architecture, replay is controlled by `SuperMimicConfig.checkpoint_replay`, and resume rejects missing or conflicting model specifications instead of loading into a default MLP.
  以命名 policy 架构替代 Joint 专属配置分支。MLP、Joint 与下游候选统一使用 `model_spec`、factory、checkpoint、sim2sim 与评估路径。所有完整检查点保存 RNG，回放由 `SuperMimicConfig.checkpoint_replay` 控制；模型配置缺失或冲突时拒绝恢复，不再静默加载到默认 MLP。

## 0.1.4 (2026-12-08)

### Added / 新增

- `SuperMimicConfig.critic_act` selects the critic activation (`elu` by default, `silu` optional) and is checked on resume. Codecs may define `denormalize(prediction, mean, std)` to customize world-model output scaling, and `error_dim` to give error statistics derived channels beyond the regression target layout. Exploration objects declaring `uses_aux = True` receive the step's auxiliary tensors. `critic_value_scale` and `ReplayBuffer.gather_windows` expose the inputs of task-owned critic fits.
  `SuperMimicConfig.critic_act` 选择 critic 激活（默认 `elu`，可选 `silu`），续训时检查一致性。codec 可定义 `denormalize(prediction, mean, std)` 自定义世界模型输出缩放，并用 `error_dim` 让误差统计包含超出回归目标布局的派生通道。声明 `uses_aux = True` 的探索对象接收当前步的辅助张量。`critic_value_scale` 与 `ReplayBuffer.gather_windows` 公开任务侧 critic 拟合所需输入。

### Fixed / 修复

- The captured critic loop holds its gradient tensors and recaptures if an extra update drops them. Full checkpoints restore `pi_avg.n_averaged` for every EMA policy configuration, not only Joint Attention. The library guide documents multi-axis head broadcasting and device-constant capture rules.
  被捕获的 critic 循环现在持有梯度张量，额外更新丢弃这些张量后会自动重捕获。完整检查点对每一种 EMA 策略配置都恢复 `pi_avg.n_averaged`，不再仅限 Joint Attention。库指南补充了多头多轴广播与设备常量的图捕获规则。

## 0.1.3 (2026-12-08)

### Added / 新增

- The learner is split into an algorithm-independent runtime, public capturable tensor kernels and the reference `SuperMimicLearner`. Seven optional task hooks cover differentiable action pipelines and controller state, aux-aware world-model features and actors, task-owned learnable modules trained with the world model, Gaussian/AR(1) exploration, extra task updates with reported metrics, and imagined-step activation checkpointing (`imag_checkpoint=True`). Enabled hooks and task modules are recorded in checkpoints; legacy MDPs and default checkpoint layouts remain compatible. The hooked arm/object tests compare eager and CUDA-graph training bitwise, including 24-step BPTT with activation recomputation.
  learner 拆分为算法无关的 runtime、公开且可捕获的张量算子和参考 `SuperMimicLearner`。七个可选任务 hook 支持可微动作管线与控制器状态、读取 aux 的世界模型输入和 actor、随世界模型训练的任务侧可学习模块、Gaussian/AR(1) 探索、带指标报告的额外任务更新，以及想象步激活重计算（`imag_checkpoint=True`）。启用的 hook 和任务模块会写入检查点；旧式 MDP 与默认检查点布局保持兼容。带 hook 的机械臂/物体测试逐位比较 eager 与 CUDA 图训练，覆盖 24 步 BPTT 与激活重计算。
- `unisupermimic.runtime` exports CUDA-graph helpers, no-sync `RunningNorm`, device-resident learning-rate updates and exploration objects for downstream loops. `unisupermimic.training.kernels` exposes world-model rollout/error, imagined steps, survival-weighted objectives, TD(lambda), critic regression and policy gradient steps without requiring inheritance from the reference learner.
  `unisupermimic.runtime` 为下游循环导出 CUDA 图工具、无同步 `RunningNorm`、设备端学习率更新与探索对象；`unisupermimic.training.kernels` 公开世界模型 rollout/误差、想象步、survival 加权目标、TD(lambda)、critic 回归和 policy gradient step，无需继承参考 learner。

## 0.1.2 (2026-12-03)

### Fixed / 修复

- `SuperMimicLearner.policy_update` hands `critic_features` the auxiliary tensors of the critic's imagined rollout with their per-state shape intact: the start state and the `horizon` imagined steps of every start, time-major like the states they belong to (`((horizon + 1) * pi_batch, *shape)`). It flattened every dimension of that batch, so a task with a non-scalar auxiliary tensor (an observation history, a grid of targets) failed in its critic input with a shape error; a scalar one, like a frame index, happened to survive because both flattenings agree on it. The imagined rewards and terminations were not affected: they already flattened the batch axis only. `tests/test_task_shapes.py` trains a retargeting task whose auxiliary tensors include a `(3, DIM)` observation history, on the CPU and from CUDA graphs.
  `SuperMimicLearner.policy_update` 交给 `critic_features` 的辅助张量现在是 critic 想象 rollout 里逐状态、保持各自形状的：每个起点的起始状态与 `horizon` 步想象状态，与其所属状态同样按时间优先排列（`((horizon + 1) * pi_batch, *shape)`）。此前这里把该批次的全部维度展平，带非标量辅助张量（观测历史、目标网格）的任务会在 critic 输入处报形状错误；标量辅助张量（如帧索引）恰好不受影响，因为两种展平对其结果相同。想象的奖励与终止不受影响：那里本来就只展平批次轴。`tests/test_task_shapes.py` 新增一个辅助张量含 `(3, DIM)` 观测历史的重定向任务形态，在 CPU 与 CUDA 图下各训练一遍。

## 0.1.1 (2026-12-03)

### Changed / 变更

- The library no longer depends on UniLab: `pip install unisupermimic` brings torch, numpy and rich only. The environment protocol (`unisupermimic.contracts.SuperMimicEnv`, with the new `SuperMimicState`) is structural and names no framework, so a UniLab environment fits as it is and any other batched, tensor-native environment (mjlab, a simulator of your own) drives the learner through an adapter with the same CUDA-graph acceleration; the library guide describes what an adapter does. NumPy, which the learner needs for the checkpointed RNG state, was only pulled in through UniLab before and is now a declared dependency. The reference logger's device line no longer comes from UniLab.
  库不再依赖 UniLab：`pip install unisupermimic` 只带入 torch、numpy 与 rich。环境协议（`unisupermimic.contracts.SuperMimicEnv`，以及新增的 `SuperMimicState`）是结构化的、不指明框架，UniLab 的环境原样可用，其他批量化张量环境（mjlab、自己的仿真器）通过适配器驱动 learner，加速完全相同；库指南写明了适配器要做什么。learner 读写检查点里的 RNG 状态需要 NumPy，此前只是经由 UniLab 间接带入，现在成为显式依赖。参考 logger 的设备信息行不再来自 UniLab。

## 0.1.0 (2026-12-03)

### Added / 新增

- The `unisupermimic` library: the SuperMimic learner as a pip-installable package. A task injects a state codec (`FloatingBaseCodec` or its own), its differentiable MDP heads, an environment that publishes the `supermimic_state` / `supermimic` records, and optionally its own actor. The learner trains it with the launch-overhead reductions on by default on NVIDIA CUDA (CUDA-graph replay of every update, device-side statistics, asynchronous metric reads), writes versioned checkpoints and reports to an injectable `TrainingSink`.
  `unisupermimic` 库：SuperMimic learner 以 pip 包形式发布。任务注入状态编解码器（`FloatingBaseCodec` 或自定义）、可微 MDP 头、发布 `supermimic_state` / `supermimic` 记录的环境，以及可选的自定义 actor。learner 在 NVIDIA CUDA 上默认开启全部 launch-overhead 优化（每次更新的 CUDA 图重放、设备端统计、异步读指标），写带版本的检查点，并向可注入的 `TrainingSink` 报告。
- A library guide ([docs/library.md](docs/library.md)) and a `make check-docstrings` gate (100 % coverage of the library).
  库指南（[docs/library.md](docs/library.md)）与 `make check-docstrings` 门槛（库的 docstring 覆盖率 100 %）。
- Configuration: `lr_schedule` (`cosine` or `constant`), `normalize_values`, `warmup_steps`, `wm_only_iterations`, `action_noise_std`, `action_clip` and an explicit `seed=` on the learner, for tasks that need a schedule of their own.
  配置：`lr_schedule`（`cosine` 或 `constant`）、`normalize_values`、`warmup_steps`、`wm_only_iterations`、`action_noise_std`、`action_clip`，以及 learner 上显式的 `seed=`，供需要自定义训练节奏的任务使用。
- `unisupermimic.contracts.task_spec` / `spec_mismatches`: the task-side facts a checkpoint must match (codec, input and goal dimensions, history length, auxiliary schema). The learner refuses to resume on another contract, and the G1 evaluator refuses to evaluate a checkpoint on one.
  `unisupermimic.contracts.task_spec` / `spec_mismatches`：检查点必须匹配的任务侧事实（编解码器、输入与目标维度、历史长度、辅助张量 schema）。learner 拒绝在不匹配的契约上续训，G1 评测器也拒绝评测不匹配的检查点。
- An opt-in Joint Attention actor, `unisupermimic.joint_attention.JointAttentionConfig`, after MetaCircle AI's SuperMimic Speedrun policy; the G1 recipe is `uv run unisupermimic-train joint-attention`. The actor attends over 10 future reference tokens and 10 observation-history tokens (4 heads, width 192), feeds each group through its own SwiGLU block and reads the joint actions from both; Muon updates the attention, SwiGLU and readout matrices and Adam the rest of the actor. The recipe defaults to 4,000 iterations and saves a checkpoint every 2,000; the evaluation and the sim2sim checks rebuild the actor layout from the run's configuration, and `algo.checkpoint_replay=true` also stores the replay buffer in the checkpoints. On BONES-SEED (learner seed 0, all 129,487 clips) 8,000 iterations reach 0.9453 mean normalized return with 177 failed clips on an RTX 4090 (MLP: 0.9300 / 235); the default recipe keeps the MLP.
  可选的 Joint Attention actor：`unisupermimic.joint_attention.JointAttentionConfig`，取自 MetaCircle AI 的 SuperMimic Speedrun 策略；G1 配方为 `uv run unisupermimic-train joint-attention`。actor 对 10 个未来参考帧 token 与 10 个观测历史 token 做注意力（4 头、宽度 192），每组各接一个 SwiGLU 块，读出层由两组共同给出关节动作；注意力、SwiGLU 与读出矩阵用 Muon 更新，actor 其余参数用 Adam。配方默认 4,000 次迭代、每 2,000 次保存检查点；评测与 sim2sim 校验从 run 的配置重建 actor 结构，`algo.checkpoint_replay=true` 时检查点同时保存回放缓冲区。BONES-SEED（learner seed 0，全部 129,487 个片段）8,000 次迭代在 RTX 4090 上达到平均归一化回报 0.9453、失败片段 177（MLP 为 0.9300 / 235）；默认配方仍是 MLP。

### Changed / 变更

- The task contract admits any task shape. A task provides a state codec and a `reward` and nothing else is required: `MdpBase` defaults the observation and the critic input to the codec's features, and the goal, the context, the observation history (one frame), the previous action, the auxiliary tensors, the soft termination, the imagination-start mask and the episode clock to "none". The records need `s`, `a`, `r`, `s1`, `done` (plus `xi`, `a_prev` and the auxiliary tensors the task declares); any other key is left alone, `ep_step` is optional (the replay buffer takes the transition's, else the state record's, else the learner counts the steps since the last `done`), and `term`, `ep_len` and `ep_ret_norm` are optional one by one and may come with the steps that end an episode only. A state may be one tensor, a tuple of tensors or a mapping, `FloatingBaseCodec(0)` describes a free body for a task's composite codec, `advance_aux` may read the imagined step (`aux_advance_reads_step`), the default `Policy` is goal-less with `goal_dim=0`, an actor needs nothing but its forward, and the goal-less exam path works. The G1 application is unchanged and trains bit for bit as before; `tests/test_task_shapes.py` trains a fixed-base arm holding an object and a one-tensor retargeting task eagerly and from CUDA graphs.
  任务契约放宽到任意任务形态。任务只需提供状态编解码器与 `reward`，其余都不再必填：`MdpBase` 把观测与 critic 输入默认为编解码器的特征，目标、上下文、观测历史（单帧）、上一动作、辅助张量、软终止、想象起点掩码与 episode 时钟默认为"无"。记录只需 `s`、`a`、`r`、`s1`、`done`（加上任务声明的 `xi`、`a_prev` 与辅助张量）；其他键一律放行，`ep_step` 可选（回放缓冲区依次取 transition 的、状态记录的，都没有则 learner 自己从上一次 `done` 计步），`term`、`ep_len`、`ep_ret_norm` 各自可选、可以只在 episode 结束的那几步出现。状态可以是单个张量、张量元组或映射，`FloatingBaseCodec(0)` 描述自由刚体供任务拼组合编解码器，`advance_aux` 可以读取想象步（`aux_advance_reads_step`），默认 `Policy` 在 `goal_dim=0` 时无目标，actor 只需有 forward，无 goal 的 exam 路径可用。G1 应用不改，训练逐位与之前相同；`tests/test_task_shapes.py` 以"带物体的固定基机械臂"与"单张量重定向任务"两种形态在 eager 与 CUDA 图下各训练一遍并逐位比对。
- The repository is a uv workspace. The library lives at the root (`src/unisupermimic`) in three layers, each a sub-package that imports only from the layers below it: `contracts` (what a task injects: `schema`, `codec`, `geometry`, `mdp`, `env`), `models` (`networks`, `optim`) and `training` (`learner`, `sink`, `replay`, `graphs`, `logger`), beside the top-level `config` and `inference` modules. The G1 task, its Hydra configuration, the training/evaluation/rendering entry points, the BONES-SEED pipeline and the sim2sim checks moved to the application package `unisupermimic_g1` under `tasks/g1_super_mimic` (distribution `unisupermimic-g1`). Import paths changed accordingly (`unisupermimic.rl.algos.supermimic.*` is gone); the console scripts keep their names.
  仓库改为 uv workspace。库位于仓库根（`src/unisupermimic`），分三层、每层是只依赖下层的子包：`contracts`（任务注入的契约：`schema`、`codec`、`geometry`、`mdp`、`env`）、`models`（`networks`、`optim`）、`training`（`learner`、`sink`、`replay`、`graphs`、`logger`），以及顶层的 `config` 与 `inference` 模块。G1 任务、其 Hydra 配置、训练/评估/渲染入口、BONES-SEED 管线与 sim2sim 校验迁到应用包 `unisupermimic_g1`（`tasks/g1_super_mimic`，发行版 `unisupermimic-g1`）。导入路径随之变化（`unisupermimic.rl.algos.supermimic.*` 已移除）；命令行入口名称不变。
- The library no longer touches process-wide state: TF32 is left to the application, the learner seeds torch's generators only through `seed=`, the observation-noise/AMP dtype and the normalizers' no-sync mode are per instance instead of module globals, and the learner constructor writes nothing. Training logs and `train_log.csv` come from the `SuperMimicLogger` sink; the core writes checkpoints only.
  库不再修改进程级状态：TF32 交给应用，learner 只通过 `seed=` 给 torch 生成器设种子，AMP dtype 与 normalizer 的 no-sync 模式是实例属性而非模块全局，learner 构造函数不写任何文件。训练日志与 `train_log.csv` 由 `SuperMimicLogger` sink 产出；核心只写检查点。
- The goal window, the observation history and the world-model codec are settings of the task's command term: `env.commands.motion.goal_frames`, `history_length` and `wm_structured`. They are no longer `algo.*` keys (`algo.goal_frames`, `algo.hist`, `algo.wm_structured` are errors now, as is every other unknown `algo.*` key); the learner reads them from the environment's MDP contract instead of keeping them equal by hand, and the environment's goal observation follows the same window. `algo.test_hidden_dims` is gone (set `algo.policy_hidden`); the run controls (`iterations`, `log_every`, `ckpt_every`) map to `RunConfig`.
  目标窗口、观测历史与世界模型编解码器是任务 command term 的设置：`env.commands.motion.goal_frames`、`history_length`、`wm_structured`。它们不再是 `algo.*` 键（`algo.goal_frames`、`algo.hist`、`algo.wm_structured` 现在会报错，其他未知的 `algo.*` 键同样报错）；learner 从环境的 MDP 契约读取，不再靠手工保持一致，环境的 goal 观测也跟随同一个窗口。`algo.test_hidden_dims` 移除（直接设置 `algo.policy_hidden`）；循环控制（`iterations`、`log_every`、`ckpt_every`）映射到 `RunConfig`。
- Checkpoints are versioned (format 2): the learner configuration, the task contract, the models, the critic's value scale, the EMA update count and the optimizers in named sections. Resuming requires a format-2 checkpoint of the same task contract; two things change on the resume path, fresh runs are unaffected: the critic's value scale and the EMA update count continue from the checkpoint instead of restarting (before, the first EMA update after a resume overwrote the deployed weights with the live policy). Checkpoints of the earlier format-1 releases remain readable for evaluation; their run's contract snapshot is translated (`algo.hist` / `algo.wm_structured` to the command term, `algo.test_hidden_dims` dropped).
  检查点带版本（格式 2）：learner 配置、任务契约、模型、critic 的 value scale、EMA 更新计数与优化器分节存放。续训需要同一任务契约的格式 2 检查点；续训路径上有两处改动（全新训练不受影响）：critic 的 value scale 与 EMA 更新计数从检查点继续，而不是重新开始（此前续训后的第一次 EMA 更新会用在线策略覆盖已部署的权重）。早期格式 1 发布的检查点仍可用于评测；其 run 的契约快照会被翻译（`algo.hist` / `algo.wm_structured` 映射到 command term，`algo.test_hidden_dims` 丢弃）。
- The evaluator builds its environment from the run's contract snapshot: the motion library (the same library under another checkout root resolves to the local one), the goal window, the history length, the codec flag and the network widths, so a run evaluates without restating its settings. `args.json` in a run directory holds the learner settings only; the full configuration is in the run's Hydra snapshot.
  评测器从 run 的契约快照构建环境：动作库（同一库在不同 checkout 根目录下解析到本地路径）、目标窗口、历史长度、编解码器开关与网络宽度，评测一个 run 无需重述其设置。run 目录下的 `args.json` 只包含 learner 设置；完整配置在 run 的 Hydra 快照里。
- `train_log.csv` writes its header whenever the file is empty (a resumed run whose log was removed gets one) and never a second one.
  `train_log.csv` 在文件为空时写表头（日志被删后续训的 run 也会得到表头），且不会写第二个。
- `LICENSE` names the copyright holder (Copyright 2026 Motphys). The `NOTICE` file is gone: the License section of the README carries the attribution it held, and the distributions ship `LICENSE` and `LICENSES/` (the licenses of the adapted code).
  `LICENSE` 写明版权方（Copyright 2026 Motphys）。`NOTICE` 文件移除：README 的 License 一节承载其署名信息，发行包携带 `LICENSE` 与 `LICENSES/`（改编代码的许可）。

- The learner's CUDA-graph replay is on by default on ROCm too (`None` / `auto` follow any CUDA device), with three provisions for the ROCm 7.2 runtime in `unisupermimic.training.graphs`: a graph is captured on the stream its warm-up ran on (the ROCm BLAS libraries allocate their per-stream workspaces lazily with `hipMalloc`, and the backward's GEMMs, on autograd's thread, would otherwise allocate inside the capture: `hipErrorStreamCaptureUnsupported`, or a hang with hipBLASLt); a graph is never relaunched while its previous replay is in flight (`hipGraphLaunch` then hits a use-after-free in the runtime's `InterceptQueue`, a SIGSEGV); and a graph above `ROCM_GRAPH_NODE_BUDGET` (16384 nodes; the default recipe's largest, the policy gradient step, has about 14k) stays eager with a warning, since the runtime crashes on replaying graphs of about 20k nodes. On one MI300X with the default recipe and the physics on the host CPU, this takes the steady-state throughput from about 2.7 to 4.7 it/s (MuJoCo; the 8,000 iterations in 28.5 min instead of 49.9) and from 2.3 to 3.7 it/s (Motrix; 36.0 min instead of 57.6); NVIDIA CUDA runs the same code as before.
  learner 的 CUDA 图重放现在在 ROCm 上也默认开启（`None` / `auto` 跟随任意 CUDA 设备），并在 `unisupermimic.training.graphs` 里对 ROCm 7.2 运行时做了三项处理：图在热身所用的流上捕获（ROCm 的 BLAS 库用 `hipMalloc` 惰性分配按流的工作区，反向的 GEMM 在 autograd 线程上执行，否则会在捕获中分配：`hipErrorStreamCaptureUnsupported`，hipBLASLt 下则挂死）；一张图上一次回放未完成时不再重新发射（否则 `hipGraphLaunch` 会触发运行时 `InterceptQueue` 的 use-after-free，进程 SIGSEGV）；超过 `ROCM_GRAPH_NODE_BUDGET`（16384 节点；默认配方最大的 policy 梯度图约 1.4 万节点）的图回退为 eager 并告警，因为运行时回放约 2 万节点以上的图会崩溃。在一张 MI300X 上用默认配方、物理在主机 CPU 上跑，稳态吞吐从约 2.7 提升到 4.7 it/s（MuJoCo；8000 轮从 49.9 分钟缩短到 28.5 分钟）、从 2.3 提升到 3.7 it/s（Motrix；8000 轮从 57.6 分钟缩短到 36.0 分钟）；NVIDIA CUDA 上的代码路径不变。
### Removed / 移除

- `tools/bench_direct_collect.py`, the prototype of the manager-versus-direct collect experiment (its conclusion is in the performance campaign notes; it no longer ran against the current environment).
  `tools/bench_direct_collect.py`：manager 与直接 collect 对比实验的原型（结论在性能专项的记录里；它已无法在当前环境上运行）。

### Fixed / 修复

- `make check` passes: ruff format, mypy and pyright are clean over the library and the application.
  `make check` 通过：ruff format、mypy 与 pyright 在库和应用上均为零错误。
- `make sync-rocm` keeps the parked default profile when repeated and `make lock-rocm` restores the default profile when the resolve fails.
  `make sync-rocm` 重复执行时保留已寄存的默认 profile，`make lock-rocm` 在解析失败时也恢复默认 profile。
- `tests/test_package.py` accepts the ROCm dependency profile, whose direct requirements add torch's ROCm triton; the library tests pass under `make sync-rocm` too.
  `tests/test_package.py` 接受 ROCm 依赖 profile（其直接依赖多出 torch 的 ROCm triton）；`make sync-rocm` 下库测试也通过。
- `unisupermimic-eval` exits cleanly. It printed its result and then crashed in `env.close()` (UniLab's termination manager zeroes a buffer that the inference-mode rollout had allocated).
  `unisupermimic-eval` 正常退出。此前它打印结果后在 `env.close()` 里崩溃（UniLab 的 termination manager 去清零一个由 inference-mode 的 rollout 分配的缓冲区）。
- The G1 motion sampler caps the starting frame at each clip's penultimate frame, terminal-only bins included, so every sampled start has a next frame (all recipes). The BONES-SEED foot-geometry check compares the MuJoCo geometry types as integers.
  G1 的动作采样器把起始帧上限压到每个片段的倒数第二帧（terminal-only 的 bin 也一样），每个采样起点都有下一帧（对所有配方生效）。BONES-SEED 的足部几何检查按整数比较 MuJoCo 的几何类型。
