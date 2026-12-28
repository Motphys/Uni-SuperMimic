<h1 align="center">UniSuperMimic</h1>

<h3 align="center">SuperMimic for UniLab: the learner as a library, and the G1 reference application</h3>

<p align="center">Languages: English | <a href="README_zh.md">简体中文</a></p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.28480"><img src="https://img.shields.io/badge/paper-arXiv--2610.28480-red" alt="Paper"></a>
  <a href="https://pypi.org/project/unisupermimic/"><img src="https://img.shields.io/pypi/v/unisupermimic" alt="unisupermimic on PyPI"></a>
  <a href="https://pypi.org/project/unilab/"><img src="https://img.shields.io/pypi/v/unilab" alt="UniLab PyPI"></a>
  <a href="#results"><img src="https://img.shields.io/badge/BONES--SEED-129%2C487%20clips-blue" alt="BONES-SEED: 129,487 clips"></a>
  <a href="#results"><img src="https://img.shields.io/badge/single%20GPU-%7E15%20min-green" alt="Single GPU: about 15 minutes"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MITNC--1.0-red" alt="MITNC-1.0 License"></a>
</p>

UniSuperMimic brings [SuperMimic](https://supermimic.github.io) to **UniLab** in two parts:

- **`unisupermimic`**, a pip-installable library holding the learner: one differentiable world model, imagination, a critic and a policy, with the whole training loop — CUDA-graph replay of every update, device-side statistics, asynchronous metric reads, checkpoints. Any task that provides the contract trains on it; the task decides the state layout, the differentiable reward and the goal. The library imports nothing from UniLab: an environment of another framework (mjlab, or your own simulator) plugs in through a small adapter.
- **The G1 reference application** (`tasks`, distribution `unisupermimic-g1`): Unitree G1 whole-body tracking with **mjwarp, MuJoCo, and Motrix** backends, pipelines for the 40-clip LAFAN1 set and the 129,487-clip BONES-SEED compact library, and entry points for training and deterministic full-library evaluation. It is the library's first customer and its acceptance test.

### Highlights

- **BONES-SEED at scale**: download, convert, filter, pack, train on, and deterministically evaluate a 129,487-clip / 47.3M-frame motion library from one repository.
- **Graph-captured fixed-shape autoreset**: unilab 1.6.4 pins body-packet storage across resets and publishes caller-owned step outputs, so the reset segment runs as a replayed CUDA graph — the default 8,000-iteration BONES-SEED recipe trains in **about 15 minutes on one RTX 4090** or **about 14 minutes on one RTX 5090**, one-off compilation excluded (mean of 3 seeds per GPU: 0.9313 and 0.9300 full-library norm return, 99.8% clip success rate).
- **Joint Attention policy**. The G1 actor attends jointly to reference and history frames using MetaCircle AI’s Joint token policy. It reached 0.9350 normalized return on BONES-SEED in 8.90 minutes on one RTX 5090 (4,000 iterations, seed 0). [SuperMimic Speedrun](https://github.com/MetaCircleAI/supermimic-speedrun)
- **Single-GPU efficiency**: mjwarp, MuJoCo, and Motrix all support an efficient one-GPU workflow; learner throughput reaches ~8.8 it/s on one RTX 4090 and ~9.7 it/s on one RTX 5090 with the graph-captured autoreset chain and the learner-side CUDA graphs. With the physics on the host CPU instead (MuJoCo or Motrix, Ryzen 9 9950X), the same recipe still trains in **about 24 minutes on one RTX 4090**.
- **Three simulation backends**: switch between mjwarp, MuJoCo, and Motrix without changing the policy or dataset configuration.

<p align="center">
  <img src="https://raw.githubusercontent.com/Motphys/Uni-SuperMimic/main/docs/assets/time_comparison.png" alt="Training wall-clock time versus reported tracking score across SuperMimic projects" width="95%">
</p>

<p align="center"><em>Training wall-clock time to the reported result, with each project's reported tracking score (log-scale time axis). USM (MLP) times exclude one-off compilation. Its two mjwarp scores are three-seed means, and its CPU simulation runs use one seed. USM (Joint Attention) shows the 4,000-iteration checkpoints from one run per GPU, including in-loop compilation. The purple row shows MetaCircle AI’s 1,600-iteration H100 record. Historical runs and ablations are archived in <a href="docs/results_history.md">docs/results_history.md</a>.</em></p>

<p align="center">
  <img src="https://raw.githubusercontent.com/Motphys/Uni-SuperMimic/main/docs/assets/supermimic_comparison.gif" alt="SuperMimic policy and reference motion comparison" width="95%">
</p>

<p align="center"><em>Solid robot: SuperMimic policy. Blue ghost: reference motion.</em></p>

Paper: [*SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model*](https://arxiv.org/abs/2610.28480), Qiayuan Liao et al.

## The Library

```bash
pip install unisupermimic              # the learner: torch, numpy and rich — no simulator, no UniLab
pip install "unisupermimic[tensorboard]"  # plus the reference training sink
```

A task provides two things and overrides the rest only when it has them:

- a **state codec**: how its state is flattened, featured, differenced and integrated (`FloatingBaseCodec` covers any floating-base robot, and a free body with `num_joints=0`; another layout brings its own — one tensor, a tuple or a mapping);
- a **reward**: the task reward, evaluated on real and imagined states alike;
- the **MDP heads** beyond those two — observation, goal, soft termination, critic features, context, auxiliary tensors — each with a default in `MdpBase`;
- an **environment** that publishes the learner's records each step under two `info` keys (`s`, `a`, `r`, `s1`, `done` and whatever else it likes); the actor (policy network) can be replaced as well.

The library also ships the depth-based SuperVisualMimic actor components
(`DepthEncoder`, `VisualTaskSpec`, and `MultiEncoderAE`). A downstream visual
task provides its camera observations, goal layout and environment adapter;
the G1 application supplies one task-specific actor factory.

```python
from unisupermimic import (
    FloatingBaseCodec,
    RunConfig,
    SuperMimicConfig,
    SuperMimicLearner,
    SuperMimicLogger,
)
from unisupermimic.contracts import MdpBase


class TrackingMdp(MdpBase):  # the task's differentiable heads over a floating-base state
    uses_previous_action = True

    def __init__(self):
        self.codec = FloatingBaseCodec(num_joints=29, structured=True)
        ...

    def reward(self, state, aux, action, previous_action): ...
    def soft_termination(self, state, aux): ...


# env: any batched tensor env (a UniLab one as is, mjlab or your own through an adapter)
#      publishing info["supermimic_state"] and info["supermimic"]
learner = SuperMimicLearner(env, SuperMimicConfig(horizon=32, pi_ema=0.995), "runs/track", seed=0)
learner.train(
    run=RunConfig(iterations=8000),
    sink=SuperMimicLogger(env_name="G1", num_envs=env.num_envs, log_dir="runs/track"),
)
policy = learner.pi_avg.module  # the deployed (EMA) policy; the codec and MDP replay it
```

The contract, the configuration and the checkpoint format are documented in [docs/library.md](https://github.com/Motphys/Uni-SuperMimic/blob/main/docs/library.md); the G1 application under `tasks` is a complete, commented example.

## Repository Structure

```text
src/unisupermimic/                 # the library (PyPI: unisupermimic)
│   ├── config.py                  # SuperMimicConfig, RunConfig
│   ├── inference.py               # Observation histories and the inference actor
│   ├── runtime.py                 # Algorithm-independent graphs, normalization, exploration, LR
│   ├── contracts/                 # what a task injects (re-exported as unisupermimic.contracts)
│   │   ├── schema.py              # Published records, task spec, checkpoint contract checks
│   │   ├── codec.py               # StateCodec protocol and FloatingBaseCodec
│   │   ├── geometry.py            # Batched rotation primitives for codecs
│   │   ├── mdp.py                 # SuperMimicMdp: the differentiable task heads
│   │   └── env.py                 # Actor and environment protocols (exams included)
│   ├── models/                    # the learner's networks and their optimizer
│   │   ├── networks.py            # World model, policy, critic, running normalization
│   │   ├── visual.py              # Depth encoder, visual task slots and shared actor
│   │   └── optim.py               # MuonAdam
│   └── training/                  # the learner and what it trains with
│       ├── learner.py             # SuperMimicLearner: collect, updates, train loop, checkpoints
│       ├── kernels.py             # Public, capturable tensor operators for custom loops
│       ├── sink.py                # TrainingSink protocol and IterationReport
│       ├── replay.py              # Device-resident replay buffer
│       ├── graphs.py              # Explicit CUDA-graph replay
│       └── logger.py              # SuperMimicLogger: the Rich / TensorBoard / CSV sink
tests/                             # library tests (fake task, graphs, checkpoints)
tasks/                           # the G1 application (distribution: unisupermimic-g1)
│   ├── src/unisupermimic_g1/
│   │   ├── env.py, mdp.py         # Manager-Based environment, motion and MDP terms
│   │   ├── evaluate.py, render.py # Deterministic evaluation and rendering
│   │   ├── conf/supermimic/       # Hydra configuration
│   │   ├── scripts/train_supermimic.py
│   │   ├── data/boneseed.py       # BONES-SEED download/convert/filter/pack CLI
│   │   ├── sim2sim.py             # Policy I/O, network shape, and asset identity checks
│   │   └── assets/robots/g1/      # G1 MJCF; meshes/URDF are downloaded and untracked
│   └── tests/                     # application tests (task, environments, evaluation)
docs/                              # Library guide, result curves, GIF
tools/                             # Asset preparation, checkpoint averaging, plots
CHANGELOG.md, LICENSE, LICENSES/, pyproject.toml, uv.lock, Makefile
```

## G1 Reference Application

The application below runs from a checkout of this repository, with the library and the application installed together by `uv`.

## Installation

Requirements: Linux, Python 3.11–3.13, and [uv](https://docs.astral.sh/uv/). A CUDA GPU is required for mjwarp training. Run all commands from the repository root. `uv run` uses `uv.lock` to synchronize the project, PyPI `unilab`, all three simulation backends, and development dependencies.

```bash
uv run unisupermimic-train --help
```

Run `uv lock` after changing dependencies.

On AMD ROCm hosts, install from the pre-resolved ROCm lockfile instead (a ROCm
PyTorch build with the same pinned dependency set):

```bash
make sync-rocm
```

CUDA-only backends (mjwarp) stay unsupported there; train with the MuJoCo
host-bridge backend (`task=g1_super_mimic/mujoco`). `make sync-rocm` swaps
`pyproject.toml`/`uv.lock` for the ROCm profile; run `make sync-default` to
switch back. Maintainers regenerate the ROCm lockfile after dependency changes
with `make lock-rocm`.

The learner's CUDA-graph replay is on by default on ROCm as well (the `algo.*`
switches follow any CUDA device). It runs with three provisions for the ROCm 7.2
runtime in `unisupermimic.training.graphs`: a graph is captured on the stream
its warm-up ran on (the ROCm BLAS libraries allocate their per-stream workspaces
lazily, and the backward's GEMMs, on autograd's thread, would otherwise allocate
inside the capture), a graph is never relaunched while its previous replay is in
flight, and a graph above `ROCM_GRAPH_NODE_BUDGET` (16384 nodes; the largest of
the default recipe, the policy gradient step, has about 14k) stays eager with a
warning. Before this, the learner ran eagerly on ROCm and every phase of an
iteration waited on the host. On one MI300X with the default recipe and the
physics on the host CPU, the learner phase is GPU-bound now and the steady-state
throughput goes from about 2.7 to 4.7 it/s (MuJoCo) and from 2.3
to 3.7 it/s (Motrix); what remains is the host work of the
CPU-physics `env.step` on that machine.

### Prepare Assets and Choose a Dataset

LAFAN1 and BONES-SEED tracking use the same G1 robot model. **Prepare only the dataset you plan to train on**; the two tracking datasets are independent.

### Shared G1 Robot Assets

If you plan to use BONES-SEED only, prepare the robot without downloading LAFAN1 motions:

```bash
uv run unisupermimic-prepare robot
```

The command prepares both shared tracking MJCF and the visual parkour robot/scene MJCF under `tasks/src/unisupermimic_g1/assets/robots/g1/`. The visual task resolves those files inside the installed application and reuses the shared mesh directory.

### Option A: LAFAN1

Use this option for the default 40-clip setup. The command prepares the shared robot and downloads the LAFAN1/G1 motions, so there is no need to run `robot` separately:

```bash
uv run unisupermimic-prepare dataset lafan1
```

The source is `lvhaidong/LAFAN1_Retargeting_Dataset`. A complete motion set contains 40 CSV files with 264,705 source frames and 36 columns per frame.

### Option B: BONES-SEED

Use this option for the large-scale setup. The dataset command prepares the shared robot assets before running the BONES-SEED pipeline:

```bash
# Full BONES-SEED pipeline: download -> convert -> filter -> pack.
uv run unisupermimic-prepare dataset bones-seed --workers 16

# With raw CSVs already downloaded, resume or run individual stages.
uv run unisupermimic-boneseed convert --workers 16
uv run unisupermimic-boneseed filter --workers 16
uv run unisupermimic-boneseed pack
```

Following `SuperMimic-Reproduced`, the pipeline resamples 120 fps CSV to 50 Hz NPZ with MuJoCo forward kinematics, applies name and feasibility filters, and packs retained clips into a 71-dimensional fp16 library. The source is Hugging Face `bones-studio/seed`, file `g1.tar.gz`.

Paths default to `data/raw/bones_seed` for raw CSV, `data/npz/bones_seed` for NPZ and manifests, and `data/library/bones_seed_compact.pt` for the training library. Conversion skips existing NPZ files unless `--overwrite` is set; `--limit` supports a small trial. The reference full-set result has about 129.5k clips and a roughly 6.7 GB fp16 library, which is resident on the training device. Raw CSV and intermediate NPZ require additional disk space.

Meshes, URDF, motion files, logs, checkpoints, and generated dataset directories are excluded by `.gitignore`. Dataset licenses remain with their respective owners.

### PHP5 and Parkour16

These visual datasets download the official archive, verify its size and SHA-256, safely extract train/test clips, validate clip and terrain-variant counts, and build compact train/test motion libraries. The official archive names, Google Drive sources, and hashes are recorded in the upstream [asset manifest](https://github.com/SuperVisualMimic/SuperVisualMimic/blob/main/src/supervisualmimic/assets.toml).

```bash
uv run unisupermimic-prepare dataset php5
uv run unisupermimic-prepare dataset parkour16
```

The default output is under `data/php5/` or `data/parkour16/`. To use another root, append `--data-root /path/to/data`.

## Training

Run commands from the repository root and set `CUDA_VISIBLE_DEVICES` to an available GPU. LAFAN1 and BONES-SEED tracking tasks use `unisupermimic-train`; the motion-file configuration selects the dataset.

### Train with LAFAN1

LAFAN1 is the default dataset, so no motion-file override is needed:

```bash
# mjwarp, 4096 parallel environments, 8000 iterations.
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-train \
  training.log_dir=runs/supermimic_mjwarp_001

# Resume this LAFAN1 run from last.pt and train to 16000 iterations.
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-train \
  algo.resume=true \
  algo.load_run=runs/supermimic_mjwarp_001 \
  algo.checkpoint=last.pt \
  algo.iterations=16000
```

### Train with BONES-SEED

After building the compact library, select it explicitly with `env.commands.motion.motion_files`. This replaces the default LAFAN1 list rather than adding to it:

```bash
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-train \
  'env.commands.motion.motion_files=[data/library/bones_seed_compact.pt]' \
  training.log_dir=runs/supermimic_boneseed_001

# Resume the BONES-SEED run with the same dataset selection.
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-train \
  'env.commands.motion.motion_files=[data/library/bones_seed_compact.pt]' \
  algo.resume=true \
  algo.load_run=runs/supermimic_boneseed_001 \
  algo.checkpoint=last.pt \
  algo.iterations=16000
```

The quoted Hydra list contains one library file, not one motion clip; clip metadata is read from the library. Keep this dataset override when resuming or evaluating a BONES-SEED run through `unisupermimic-train`.

### Train Visual Parkour

Visual parkour uses the same Hydra trainer and run controls as tracking tasks. Parkour16 is the default dataset:

```bash
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-train \
  task=g1_super_mimic/mjwarp_visual \
  algo.iterations=90001 \
  training.log_dir=runs/visual_parkour_001

# Resume the run to a new total iteration target.
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-train \
  task=g1_super_mimic/mjwarp_visual \
  algo.resume=true \
  algo.load_run=runs/visual_parkour_001 \
  algo.checkpoint=last.pt \
  algo.iterations=160000
```

For PHP5, select both the packed library and matching terrain split:

```bash
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-train \
  task=g1_super_mimic/mjwarp_visual \
  'env.commands.motion.motion_files=[data/php5/php_g1_train.pt]' \
  env.commands.motion.terrain_dir=data/php5/php_g1_npz_split/train \
  algo.iterations=20001 \
  training.log_dir=runs/visual_php5_001
```


### Train Joint Attention on BONES-SEED

Run the following command after preparing the G1 assets and the compact motion library at `data/library/bones_seed_compact.pt`.

```bash
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-train joint-attention
```

The recipe uses 4,096 mjwarp environments and saves a checkpoint every 2,000 iterations. It trains for 4,000 iterations by default. To run the 8,000-iteration experiment, append `algo.iterations=8000`.

### Backend and Other Options

The backend selection is independent of the dataset. For example, the following commands use the default LAFAN1 library; add the BONES-SEED motion-file override to use that library instead:

```bash
# Select MuJoCo through the task owner.
uv run unisupermimic-train \
  task=g1_super_mimic/mujoco \
  training.log_dir=runs/supermimic_mujoco_001

# Select Motrix through the task owner.
uv run unisupermimic-train \
  task=g1_super_mimic/motrix \
  training.log_dir=runs/supermimic_motrix_001
```

Use the same `task=g1_super_mimic/<backend>` override when resuming or evaluating a MuJoCo or Motrix run. All three backends apply the same friction, center-of-mass, and joint-offset domain randomization. Use Hydra syntax for other configuration overrides. For a quick smoke run, override options such as `algo.num_envs`, `algo.iterations`, `algo.wm_hidden`, `algo.policy_hidden`, and `algo.compile=false`. See `tasks/src/unisupermimic_g1/conf/supermimic/config.yaml` for the complete default configuration.

The optimizer remains Adam by default. To use Muon for the hidden weight matrices of the policy and world model (with Adam retained for input/output layers, vectors, normalizers, and the critic), add:

```bash
algo.pi_opt=muon algo.wm_opt=muon
```

Muon uses `match_rms_adamw` scaling, so the existing `algo.lr` and cosine schedule are reused. The two options can also be enabled independently.

## Evaluation

Evaluation starts every motion from its first frame, disables observation and action noise, and runs the complete clip. Finished environments are recycled for pending clips, with longer clips scheduled first to avoid a long idle batch tail. The standalone evaluator uses at most 16,384 parallel environments by default; use `unisupermimic-eval --num_envs N` to fit a smaller GPU. Strict sim2sim validation checks policy I/O, network shape, motion library, and MJCF identity before environment construction.

Visual checkpoints use the same evaluator and flags. It loads the held-out split from the run configuration and dispatches to the saved visual actor; `--mode` selects clock or commander rollout:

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

For a visual parkour clip, add `--video_clip` with a clip name or zero-based test-split index. The MP4 defaults to `<run_dir>/<run_dir_name>_<mode>_<video_clip>.mp4`; pass `--video_output` to choose another path:

```bash
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-eval \
  --backend mjwarp \
  --run_dir runs/visual_parkour_001 \
  --mode clock \
  --video_clip 0
```

The standalone evaluator and video exporter accept `--backend mjwarp`, `--backend mujoco`, or `--backend motrix` and default to mjwarp:

```bash
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-eval \
  --backend mjwarp \
  --ckpt runs/supermimic_mjwarp_001/ckpt_012000.pt
```

### Viser Batch Playback

Add `--viser` to direct checkpoint evaluation to inspect multiple deterministic rollouts in a browser. This reuses UniLab's Viser renderer, so neither a local display nor `MUJOCO_GL` is required:

```bash
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-eval \
  --backend mjwarp \
  --ckpt runs/supermimic_mjwarp_001/ckpt_012000.pt \
  --viser \
  --viser_max_envs 16 \
  --viser_port 8080
```

The evaluator reads `run_config.json` beside the checkpoint and reuses its recorded motion library, so no separate motion-file override is needed. The example above selects the run's LAFAN1 library. To render BONES-SEED instead, select a BONES-SEED checkpoint; its run configuration automatically selects `data/library/bones_seed_compact.pt`:

```bash
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-eval \
  --backend mjwarp \
  --ckpt runs/supermimic_boneseed_001/ckpt_012000.pt \
  --viser \
  --viser_max_envs 16
```

If `run_config.json` is absent, evaluation falls back to the default LAFAN1 library.

Open <http://localhost:8080>. The **Controls** panel switches between the batch grid and a single environment, and provides pause, single-step, and speed controls. Viser mode creates at most 16 simulation environments by default; use `--num_envs N` to change the runtime batch size and `--viser_max_envs N` to cap the number visible in the grid. Finished environments load pending clips and restart their assigned clips after the library is exhausted. Additional options include `--render_spacing`, `--viser_display single`, `--viser_env_idx`, `--start_paused`, and `--speed`. Press Ctrl+C in the terminal to stop the server.

Visual parkour Viser playback uses one environment and one held-out test clip. `--viser_clip` accepts a clip name or zero-based index and defaults to clip 0:

```bash
CUDA_VISIBLE_DEVICES=0 uv run unisupermimic-eval \
  --backend mjwarp \
  --run_dir runs/visual_php5_001 \
  --mode clock \
  --viser \
  --viser_clip 0 \
  --viser_port 8080
```

The clip restarts after it ends. The **Controls** panel has **Previous Clip** and **Next Clip** buttons, plus pause, step, and speed controls.

For a remote GPU server, forward the port before opening the browser: `ssh -L 8080:localhost:8080 <server>`. Viser playback is interactive and does not write an MP4; use the video exporter below for file output.

## Video Export

The following command rolls out `jumps1_subject1` continuously from a checkpoint, trims the result to the jumping segment from 6–14 seconds, and writes a 25 fps comparison MP4:

```bash
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl uv run unisupermimic-video \
  --backend mjwarp \
  --ckpt runs/supermimic_mjwarp_001/ckpt_012000.pt \
  --clip jumps1_subject1 \
  --start 6 \
  --seconds 8 \
  --output docs/assets/supermimic_comparison.mp4
```

By default, the reference root XY is aligned with the policy to highlight whole-body tracking. Pass `--global-ghost` to preserve the reference motion's global displacement.

## Results

Previous result tables and ablations (LAFAN1, the 12000-iteration BONES-SEED run, EMA/no-sync, Muon, and the pre-graph default recipe) are archived in [docs/results_history.md](https://github.com/Motphys/Uni-SuperMimic/blob/main/docs/results_history.md).

The default recipe trains with unilab 1.6.4's fixed-shape autoreset chain enabled through the single `env.autoreset_cuda_graph` switch: masked autoreset, persistent step buffers, deferred finite validation, and reset-segment CUDA graph capture on top of the task-side fixed-address state-publication carriers. Deterministic evaluation keeps the selected-row reset lifecycle, so the evaluation contract is unchanged. On a CUDA device (NVIDIA CUDA or ROCm) the learner also replays its fixed-shape work from CUDA graphs, on by default: the critic loop and the world-model and policy gradient steps (`algo.critic_update`, `algo.wm_graph`, `algo.policy_graph`), their optimizer steps (`algo.optimizer_graph`), and the learner's own work around each `env.step` of a collect step (`algo.collect_graph`). Each replay is bit-identical to the eager computation, and each switch takes the eager path on other devices.

Three seeds per GPU (mjwarp, 4096 environments, one RTX 4090 or one RTX 5090 per seed, the complete 129,487-clip library); deterministic full-library evaluation with 16,384 environments from frame zero without noise. A failed clip is one whose rollout hard-terminates (falls) before the clip ends — the SuperMimic-family protocol. Reported numbers are the mean of the three seeds. Training time is the learner wall time of the 8,000 iterations with one-off compilation removed: the first-iteration `torch.compile` stall (5–12 s in these runs, depending on the compile cache) is subtracted, so the number does not depend on the cache state.

| default recipe (8000 iterations) | GPU | norm return | frame-weighted | failed clips | success rate | training time (compile excluded) |
|---|---|---:|---:|---:|---:|---:|
| `env.autoreset_cuda_graph` + learner CUDA graphs | 1× RTX 4090 | **0.9313** | **0.9270** | **230** | **99.82%** | **15.1 min** |
| `env.autoreset_cuda_graph` + learner CUDA graphs | 1× RTX 5090 | **0.9300** | **0.9258** | **213** | **99.84%** | **13.8 min** |

Steady-state learner throughput is ~8.8 it/s on one RTX 4090 and ~9.7 it/s on one RTX 5090 (iterations 1000–8000). The RTX 5090 host (Xeon Platinum 8380) has roughly a third of the single-core speed of the RTX 4090 hosts (Ryzen 9 9950X); with the learner-side CUDA graphs the host's remaining work per iteration is below the GPU time on both machines, so the iteration time is set by the GPU.

![Training curves, per-iteration mean of 3 seeds, RTX 4090 vs RTX 5090](https://raw.githubusercontent.com/Motphys/Uni-SuperMimic/main/docs/assets/graph8k_curves.png)

The same default recipe also runs with the physics on the host CPU: `task=g1_super_mimic/mujoco` and `task=g1_super_mimic/motrix` step the 4096 environments with MuJoCo or Motrix on the CPU while the environment tensors and the learner stay on the GPU, so the learner-side CUDA graphs above remain on. Single seed on one RTX 4090 with a Ryzen 9 9950X host, and on one MI300X (ROCm) with a Xeon 8568Y+ host; same evaluation and time convention as above:

| default recipe (8000 iterations) | physics | GPU | norm return | frame-weighted | failed clips | success rate | training time (compile excluded) |
|---|---|---|---:|---:|---:|---:|---:|
| `task=g1_super_mimic/mujoco` | MuJoCo (CPU) | 1× RTX 4090 | **0.9314** | **0.9271** | **195** | **99.85%** | **24.7 min** |
| `task=g1_super_mimic/mujoco` | MuJoCo (CPU) | 1× MI300X | **0.9307** | **0.9263** | **209** | **99.84%** | **28.5 min** |
| `task=g1_super_mimic/motrix` | Motrix (CPU) | 1× RTX 4090 | **0.9303** | **0.9260** | **266** | **99.79%** | **23.4 min** |
| `task=g1_super_mimic/motrix` | Motrix (CPU) | 1× MI300X | **0.9321** | **0.9278** | **255** | **99.80%** | **36.0 min** |

Steady-state throughput is ~5.4 it/s (MuJoCo) and ~5.7 it/s (Motrix) on the RTX 4090, with the GPU busy about half of the time, and ~4.7 and ~3.7 it/s on the MI300X (the ROCm notes in the Installation section say what limits that host). The comparison figure above also lists single-seed runs of both backends on M5 Ultra, measured on main before #72 and #74.

### Joint Attention on BONES-SEED

Each run used learner seed 0. We evaluated each checkpoint from frame zero across all 129,487 clips. At 8,000 iterations on the RTX 4090, Joint Attention reduced failed clips from 235 to 177 and took about three more minutes to train than the MLP.

| Policy | GPU | Iterations | Mean normalized return | Failed clips | Training time (min) |
|---|---|---:|---:|---:|---:|
| MLP | RTX 4090 | 8,000 | 0.9300 | 235 | 16.96 |
| Joint Attention | RTX 4090 | 4,000 | 0.9353 | 319 | 10.23 |
| Joint Attention | RTX 5090 | 4,000 | 0.9350 | 237 | 8.90 |
| Joint Attention | RTX 4090 | 8,000 | 0.9453 | 177 | 20.12 |
| Joint Attention | RTX 5090 | 8,000 | 0.9455 | 180 | 17.46 |

Training time is cumulative learner wall time, including compilation inside the training loop. Evaluation was timed separately. The RTX 5090 run reused the compiler cache from an earlier run.

## Tests

```bash
make check       # ruff, mypy, pyright (library and application)
make test        # Unit tests on the available device; CUDA-graph tests need an NVIDIA GPU
make test-all    # Also the production backend tests (mjwarp, MuJoCo, Motrix)
make check-docstrings   # The library's docstring gate
uv run tools/prepare_supermimic_assets.py --validate-only
```

## License

The repository code is released under [MITNC-1.0](LICENSE) (MIT + NO CLAUDE); Copyright 2026 UniLab Team. The implementation was developed with reference to the SuperMimic reference code in `supermimic_vibed`, the BONES-SEED data pipeline was adapted from SuperMimic-Reproduced, and the training logger is adapted from UniLab's logging (Apache-2.0); their licenses and original copyright notices are preserved in `LICENSES/`. The Newton-Schulz orthogonalization and the learning-rate adjustment of the Muon optimizer follow PyTorch (BSD-3-Clause; `LICENSES/BSD-3-PyTorch.txt`). UniLab and UniSim are separate upstream projects with their own licenses; MuJoCo/mjwarp, MotrixSim, and the datasets keep their own licenses. This repository does not relicense those external dependencies or downloaded assets.
