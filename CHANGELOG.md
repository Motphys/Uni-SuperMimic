# Changelog / 变更日志

UniSuperMimic follows [Semantic Versioning](https://semver.org/). Every user-visible change lands under `Unreleased` with an English entry followed by its Chinese translation; release maintainers rename the section at release time.
UniSuperMimic 遵循[语义化版本](https://semver.org/)。每项用户可见的变更先记录在 `Unreleased` 下（英文在前、中文在后），发版时由维护者改写为版本号。

## Unreleased

### Added / 新增

- The `unisupermimic` library: the SuperMimic learner as a pip-installable package. A task injects a state codec (`FloatingBaseCodec` or its own), its differentiable MDP heads, an environment that publishes the `supermimic_state` / `supermimic` records, and optionally its own actor. The learner trains it with the launch-overhead reductions on by default on NVIDIA CUDA (CUDA-graph replay of every update, device-side statistics, asynchronous metric reads), writes versioned checkpoints and reports to an injectable `TrainingSink`.
  `unisupermimic` 库：SuperMimic learner 以 pip 包形式发布。任务注入状态编解码器（`FloatingBaseCodec` 或自定义）、可微 MDP 头、发布 `supermimic_state` / `supermimic` 记录的环境，以及可选的自定义 actor。learner 在 NVIDIA CUDA 上默认开启全部 launch-overhead 优化（每次更新的 CUDA 图重放、设备端统计、异步读指标），写带版本的检查点，并向可注入的 `TrainingSink` 报告。
- A library guide ([docs/library.md](docs/library.md)) and a `make check-docstrings` gate (100 % coverage of the library).
  库指南（[docs/library.md](docs/library.md)）与 `make check-docstrings` 门槛（库的 docstring 覆盖率 100 %）。
- Configuration: `lr_schedule` (`cosine` or `constant`), `normalize_values`, `warmup_steps`, `wm_only_iterations`, `action_noise_std`, `action_clip` and an explicit `seed=` on the learner, for tasks that need a schedule of their own.
  配置：`lr_schedule`（`cosine` 或 `constant`）、`normalize_values`、`warmup_steps`、`wm_only_iterations`、`action_noise_std`、`action_clip`，以及 learner 上显式的 `seed=`，供需要自定义训练节奏的任务使用。
- `unisupermimic.contracts.task_spec` / `spec_mismatches`: the task-side facts a checkpoint must match (codec, input and goal dimensions, history length, auxiliary schema). The learner refuses to resume on another contract, and the G1 evaluator refuses to evaluate a checkpoint on one.
  `unisupermimic.contracts.task_spec` / `spec_mismatches`：检查点必须匹配的任务侧事实（编解码器、输入与目标维度、历史长度、辅助张量 schema）。learner 拒绝在不匹配的契约上续训，G1 评测器也拒绝评测不匹配的检查点。

### Changed / 变更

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
