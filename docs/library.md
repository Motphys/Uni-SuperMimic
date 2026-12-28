# The `unisupermimic` library

`unisupermimic` is the SuperMimic learner as a library: one differentiable world
model, imagination, a critic and an EMA policy, trained by a loop that keeps a
fast GPU busy (explicit CUDA-graph replay of every update, device-side
statistics, asynchronous metric reads). The library knows nothing about a
robot, a simulator or a dataset. **A task provides two things, a state codec
and a reward, and trains.** Everything else has a default and is overridden
only when the task has it:

| The task provides | Where it lives | The library provides |
| --- | --- | --- |
| a **state codec** | task | `StateCodec` protocol, `FloatingBaseCodec` (a floating-base robot, or a free body with `num_joints=0`) |
| a **reward** | task | `MdpBase`: the defaults of every other head |
| the heads the task does have: observation, goal, soft termination, critic features, context, auxiliary tensors, ... | task, overriding the defaults | `SuperMimicMdp` protocol |
| an **environment** publishing `s`, `a`, `r`, `s1`, `done` per step | task (any tensor-native environment) | record schemas and fail-closed validation of the required fields |
| an **actor** (optional) | task | the default `Policy`, goal-conditioned or goal-less |
| the learner, replay, optimizer, graphs, checkpoints, loop | — | `SuperMimicLearner`, `ReplayBuffer`, `MuonAdam`, `CapturedUpdate` |

The G1 application under [`tasks`](../tasks) is a
complete example (a floating-base robot tracking a motion); this page is the
reference, and [`tests/test_task_shapes.py`](../tests/test_task_shapes.py) holds
two more in full: a fixed-base arm holding an object and a one-tensor retargeting
task.

```bash
pip install unisupermimic                  # torch, numpy and rich: no simulator, no UniLab
pip install "unisupermimic[tensorboard]"   # + the reference training sink
```

## The task contract

### State codec

The world model never touches a task's state directly; it asks a codec. A codec
describes one state layout:

| Member | Meaning |
| --- | --- |
| `state_dim` | width of `flatten`: what the replay buffer stores |
| `feature_dim` | width of `features`: the state part of the world-model input |
| `increment_dim` | width of `targets`: the world-model output layout |
| `error_dim` | optional width of `increments` / `error` and their running scale; defaults to `increment_dim`, allowing derived error groups beyond the output layout |
| `action_dim` | width of one action |
| `denormalize(prediction, mean, std)` | optional world-model output transform; defaults to `prediction * std + mean`, with a legacy fallback for codecs without the method |
| `error_floor` | per-channel minimum for the increment scale in the world-model loss |
| `flatten` / `unflatten` | state batch to `(batch, state_dim)` and back |
| `features` | the state as the world model reads it (for a robot: translation- and heading-invariant) |
| `increments` | increments between two states (the error scale) |
| `targets` | what the world model regresses for a transition |
| `integrate(state, target, action)` | applies one denormalized network output |
| `error(predicted, target)` | the loss error in the target layout |
| `to(device)` | a copy for a learner running off the environment device |
| `spec()` | a JSON description recorded in checkpoints |

All methods broadcast over leading batch dimensions, take and return `float32`
tensors, and are differentiable where the imagination needs gradients. A state
is whatever `unflatten` returns: one tensor, a tuple of tensors (nested or not)
or a mapping. The learner stacks, slices and concatenates states itself through
the layout helpers of `unisupermimic.contracts.codec` (`state_stack`,
`state_rollout`, `state_slice`, `state_batch_size`, ...), so a task with
another layout brings its codec and nothing else.

`FloatingBaseCodec(num_joints, structured=False, dt=0.02)` is the reference
implementation for a floating-base robot with scalar joints. Its state is a
`FloatingBaseState`: `(root position, root rotation matrix, root linear
velocity, root angular velocity, joint positions, joint velocities)`,
serialized as `[position(3), quaternion wxyz(4), linear velocity(3), angular
velocity(3), joint positions(J), joint velocities(J)]`. With `structured=True`
the regression target switches from plain increments to semi-implicit
integration: velocities are predicted as increments while positions and the
root rotation follow a trapezoidal velocity drift plus a learned residual.
`num_joints=0` describes a free body (an object): the same six-tuple with empty
joint tensors, a building block for a composite codec — an arm plus the object
it manipulates — rather than a task codec by itself. `flatten_state`,
`unflatten_state` and `invariant_features` are the same three functions as free
helpers for task code.

The rotation primitives the codecs use (`quat_to_mat`, `so3_exp`, `so3_log`,
`yaw_mat`, `matmul`, `matvec`, ...) live in `unisupermimic.contracts.geometry`.

### MDP heads

`SuperMimicMdp` is a structural protocol: any object with these members is an
MDP. A task implements `codec` and `reward`; `MdpBase` holds the defaults of
everything else, and a task overrides the ones it has. Every method runs on
real and on imagined states alike, broadcasts over leading batch dimensions and
must keep fixed shapes and never synchronize with the host: the hot ones run
inside compiled functions and captured CUDA graphs. The minimal task is a
codec and a reward:

```python
class RetargetMdp(MdpBase):
    def __init__(self) -> None:
        self.codec = MyCodec()  # one tensor state, increments are differences

    def reward(self, state, aux, action, previous_action):
        return torch.exp(-(state[:, :4] - action).square().mean(-1))
```

| Member | Default | Meaning |
| --- | --- | --- |
| `codec` | required | the task's state codec |
| `reward(state, aux, action, previous_action)` | required | the reward of the step that **landed in** `state`: `state` and `aux` are the landing state and its auxiliary tensors, `action` the action that led there, `previous_action` the one before it (`None` unless `uses_previous_action`) |
| `context_dim`, `goal_dim` | `0` | widths of the context `xi` and of the goal; `0` means the task has none, and the records then carry no `xi` anywhere |
| `obs_dim` | `codec.feature_dim` | width of one `observe` frame |
| `history_length` | `1` | observation frames the actor consumes; the learner keeps this history |
| `uses_previous_action` | `False` | whether the heads read the previous action; publishes and stores `a_prev` when true |
| `max_step_reward` | `1.0` | the largest per-step reward; normalizes logged statistics only |
| `aux_schema` | `{}` | per-step task tensors (a motion frame index, ...) as `{name: TensorSpec}`, stored in replay and handed to every head; a name may not shadow a record field |
| `advance_aux(aux)` | `{}` | `aux` one imagined step later. A task whose auxiliary tensors move with the imagined step sets `aux_advance_reads_step = True` and accepts the step (`**step`, or `next_state` / `action` keyword parameters): it then receives the imagined landing state and the action that led there |
| `dynamics_action(state, actor_output, aux)` | identity | the action consumed by both simulator and world model, plus the controller aux for imagination; collection runs actor output → exploration → clip → this head. The environment publishes the corresponding real controller aux on its records |
| `wm_features(state, action, normalized_context, aux)` | `codec.features(state) || action || normalized_context` | world-model input features, including aux-indexed object/terrain embeddings; replay windows carry aux for this head |
| `learned_modules` | `{}` | named task `nn.Module`s optimized with the world model, frozen during the policy gradient, snapshotted with its graph and saved under `models["task_modules"]` |
| `extra_updates()` | `()` | callables run after `policy_update`; each returns scalar tensor metrics included in `IterationReport` and period means. A callable may use `CapturedUpdate` itself for graph replay. `critic_value_scale` and `ReplayBuffer.gather_windows` expose the inputs of critic-like fits; use `zero_grad(set_to_none=False)` when sharing the captured critic optimizer (dropped gradients are detected and force recapture) |
| `observe(state, previous_action, context, aux)` | `codec.features(state)` | one observation frame for the actor history |
| `add_noise(obs)` | unchanged | the real sensors' corruption (also applied to imagined histories) |
| `goal(state, aux)` | `None` | the current-step goal input of the actor |
| `soft_termination(state, aux)` | `0` | the differentiable termination probability in `[0, 1]` |
| `critic_features(state, aux, normalized_context)` | `codec.features(state)` | the privileged critic input |
| `normalize_context(context)` | unchanged | the context as the world model and critic read it |
| `valid_imagination_start(state, aux, horizon)` | every start | whether a rollout of `horizon` steps may start here |
| `to(device)` | the MDP itself | a copy for a bridged learner whose MDP holds tensors on the environment device |

`context` is the context `xi` (a `torch.Tensor`) for a task that has one and
`None` otherwise, and likewise `normalized_context`; a task declares the
parameter as it uses it (`torch.Tensor` when its `context_dim` is set). Random
draws in `add_noise` must come from torch's default generator on the task's
device: a captured CUDA graph replays exactly what the eager step would draw.
A head that synchronizes with the host (a host branch on a tensor, `.item()`)
breaks the capture; `torch.cuda.set_sync_debug_mode("error")` turns any such
call into an error while the learner runs. Heads must broadcast over every
leading axis, not just one batch axis: `codec.error` receives
`(batch, window, ...)` during WM training and `observe` receives
`(batch, history, ...)` when a replay history is built. Move every constant a
head reads to the learner's device before capture; a `.to(device)` inside a
captured body is a host-to-device copy and fails. `mdp.to(device)` is called
only for a bridged learner, so a same-device task prepares these constants when
it builds its MDP.

### Environment records

The environment satisfies `unisupermimic.contracts.SuperMimicEnv`, a structural
protocol that names no framework: `num_envs`, `device`, `init_state()`,
`step(actions)`, `state` (the state object needs nothing but an `info` mapping,
`SuperMimicState`) and the `supermimic_mdp` property. A UniLab environment has
these members as it is; any other batched environment provides them through an
adapter (see [below](#an-environment-of-another-framework)). Each step it
publishes two dictionaries of
`(num_envs, ...)` tensors on its device. The learner requires five fields and
leaves everything else alone:

| Key | Published | Always required | Required once the task declares it | Logging only |
| --- | --- | --- | --- | --- |
| `info["supermimic_state"]` | before every step, also from `init_state()` | `s` | `xi` (when `context_dim`), `a_prev` (when `uses_previous_action`), the auxiliary tensors of `aux_schema` | `ep_step` |
| `step().info["supermimic"]` | after every step, the pre-reset transition | `s`, `s1`, `a`, `r`, `done` | the same per-step tensors | `ep_step`, `term`, `ep_len`, `ep_ret_norm` |

Episode boundaries come from `done`: the learner reads whatever the
environment publishes after an autoreset. The episode clock `ep_step` (the
steps since the episode start, 0 on the first) is optional: the replay buffer
takes the transition's, else the one of the state it started from, else counts
the steps since the last `done` itself, and the actor's history restarts on the
state record's `ep_step == 0`, else on that count. **A count of its own only
follows `done`**: an environment that also resets rows without one (a
hand-written `init_state()` between collects, a time limit that resets without
`done`) publishes the clock. `ep_len`, `ep_ret_norm` and `term` are
independent of one another — full-width with zeros on the rows without an
episode end, or come with the steps that end an episode only — and only feed
the log. Any other key, tensor or not, is passed through untouched.

The learner validates the first records against the schema derived from the
MDP and fails closed on a missing, mis-shaped or mis-typed required tensor
(`unisupermimic.contracts.validate_record`); an `ep_step` that is present must
be an integer scalar. Integer fields may arrive as `int32` or `int64`.

Captured CUDA graphs inside the environment replay recorded device work only,
so an environment that captures its reset segment publishes through persistent
tensors (see the G1 environment's fixed-address carriers in
`tasks/src/unisupermimic_g1/env.py`).

Exams (`SuperMimicConfig.exam_frac`) need the `ExamEnv` hook
`enable_supermimic_exams(num_rows)`; margin mode (`exam_margin`) also needs
`configure_supermimic_exam_margin(...)` and `refresh_supermimic_exam_clips(...)`.

### An environment of another framework

The protocol is structural and the library imports nothing from UniLab:
`pip install unisupermimic` brings torch, numpy and rich, and a UniLab
environment satisfies `SuperMimicEnv` as it is. Any other batched, tensor-native
environment — mjlab's, or a simulator of your own — drives the learner through an
adapter that provides the members above. The learner's acceleration does not
depend on what runs behind `step`: the CUDA-graph replay of every update, the
device-side statistics and the asynchronous metric reads are the same on any of
them. What the step itself costs is the environment's own. An adapter that wants
the collect step to stay asynchronous keeps to the rules the G1 environment
follows:

- **Shapes and devices are fixed.** Every record tensor is `(num_envs, ...)` on
  the environment's `device`. The learner copies each step's records into its own
  buffers before its captured collect step reads them, so the environment may
  hand out fresh tensors every step. A learner on another device than its
  environment bridges the records; `device` tells it.
- **`done` and the landing state.** `s1` is the state the step landed on, before
  the reset of the rows whose `done` is set, and the next `supermimic_state`
  record describes the state after that reset. An environment that resets in
  place and returns the post-reset observation (mjlab with `auto_reset=True`) is
  wrapped with the reset deferred: read the terminal state, publish the
  transition, then reset those rows.
- **Host reads serialize.** A read of a device tensor on the host inside the
  adapter — a `.item()`, or the `.nonzero()` that finds the rows to reset — is
  correct, but it drains the GPU before the learner issues the next step. With
  `no_sync` on (the default) the learner runs its whole iteration without one;
  an adapter that resets without a host read keeps the whole step asynchronous,
  and one that cannot loses just that time.
- **The exam hooks are optional.** `enable_supermimic_exams` (and, in margin
  mode, `configure_supermimic_exam_margin` and `refresh_supermimic_exam_clips`)
  stay out of the adapter as long as `exam_frac` is zero.

### The actor

By default the learner builds `Policy(obs_dim, goal_dim, action_dim,
hist=history_length, z_dim, policy_hidden)`: with a goal, a goal encoder whose
latent conditions a decoder over the observation history; with `goal_dim=0`, a
decoder over the history alone. A task with another input layout injects its
own actor: any `nn.Module` with

```python
def forward(
    self, obs_hist: torch.Tensor, goal: torch.Tensor | None
) -> torch.Tensor: ...  # (batch, hist, obs) -> (batch, action_dim)
def update_normalizers(
    self, obs: torch.Tensor, goal: torch.Tensor | None
) -> None: ...  # optional: real collected data, once per step


muon_modules: tuple[
    nn.Module, ...
]  # optional: the submodules whose hidden Linear weights Muon takes
```

The forward runs inside captured graphs during collection and imagination:
fixed shapes, no host synchronization. An actor declaring `uses_aux = True`
instead implements `forward(obs_hist, goal, aux)` and, when present,
`update_normalizers(obs, goal, aux)`. The EMA average covers the actor's
parameters and buffers. The default `pi_opt="muon"` needs at least three
`nn.Linear` layers in the actor; a smaller one goes with `pi_opt="adam"`.

For depth-based visual tasks, the package provides `DepthEncoder`,
`VisualTaskSpec`, and `MultiEncoderAE`. A task declares the goal width and
encoder constructor for each slot; its environment and MDP provide the
concatenated goals and allocate each collected batch across those slots. The
visual actor exposes its latent behavior-cloning loss and Muon modules through
the same hooks above, so it trains through `SuperMimicLearner` without a
separate learner loop:

Set `goal_is_nondifferentiable=True` for sensor-only task goals. This lets the
latent-BC branch reuse the policy embedding when a concatenated goal inherits
`requires_grad` from another task slot.

```python
from unisupermimic import DepthEncoder, MultiEncoderAE, VisualTaskSpec
from unisupermimic.models.visual import build_mlp


def build_motion_encoder(obs_dim, history_length, hidden, latent_dim):
    del obs_dim, history_length
    return build_mlp(motion_goal_dim, hidden, latent_dim)


def build_depth_encoder(obs_dim, history_length, hidden, latent_dim):
    return DepthEncoder(
        image_shape=(height, width),
        command_dim=command_dim,
        obs_dim=obs_dim,
        history_length=history_length,
        hidden_dims=hidden,
        latent_dim=latent_dim,
    )


actor = MultiEncoderAE(
    obs_dim=mdp.obs_dim,
    action_dim=mdp.codec.action_dim,
    task_specs=[
        VisualTaskSpec("motion", motion_goal_dim, build_motion_encoder, normalize_goal=True),
        VisualTaskSpec("vision", height * width + command_dim, build_depth_encoder),
    ],
    slot_mix={"motion": 0.5, "vision": 0.5},
    history_length=mdp.history_length,
)
learner = SuperMimicLearner(env, config, checkpoint_dir, actor=actor, seed=0)
```

`build_visual_actor` in the G1 application supplies its own dimensions and
motion/vision mix. A downstream task supplies its camera observations, goal
layout, MDP, and environment adapter; the core package does not include a
camera backend or task configuration.

For custom exploration, pass `exploration=Gaussian(std)` or
`exploration=AR1(rho, scale)` to `SuperMimicLearner` instead of setting
`action_noise_std`. AR(1) keeps its state in device buffers, resets rows at
episode starts, and accepts scalar, per-joint or per-environment scales. A
custom exploration declaring `uses_aux = True` is called as
`exploration(actor_output, aux)`, mirroring the aux-aware actor contract.
`imag_checkpoint=True` recomputes each imagined step in backward, reducing
activation memory at the cost of another forward; it works inside policy
graphs and does not change the gradient operations.

The G1 application resolves built-in and downstream policies through the same named-architecture
registry (`unisupermimic_g1.architectures`). A `PolicyArchitecture` declares its version, shape
fields, actor builder and optional legacy checkpoint decoder. `register_architecture` adds a
candidate without changing the learner or evaluator. `model_spec_from_config` resolves the training
specification, `actor_factory_for_spec` constructs it for training, and the default G1 evaluator
uses the same registry for deployment. Unknown names and versions fail closed. Candidate-specific
code stays downstream; the registry contains no architecture-specific branches in the learner.

## Runtime and tensor operators

`unisupermimic.runtime` is independent of the reference algorithm. It exports
`CapturedUpdate`, `ReplayGuard`, `snapshot_tensors`,
`cumprod_without_host_sync`, no-sync `RunningNorm`, exploration and
`set_lr(optimizer, value)`. The latter fills an existing device learning-rate
tensor instead of replacing it, as required by a capturable optimizer. Keep
hot constants on the device, use capturable fused Adam and in-place gradient
zeroing inside captured bodies, and list every output that must outlive the
next replay in `clone_outputs`.

`unisupermimic.training.kernels` exposes the reference math for custom loops:
`world_model_rollout`, `world_model_error`, `imagined_step`,
`survival_weighted_objective`, `td_lambda`, `critic_regression`,
`clip_policy_gradients` and `policy_gradient_step`. Each is capturable; no
inheritance from `SuperMimicLearner` is needed.

When measuring a kernel change, discard the first profiled iteration
(profiling can trigger compilation and autotuning), never overlap a timing run
with compilation/capture on another GPU, and compare same-time A/B runs by
environment-step count when fractional `utd` makes iterations bimodal. Do not
trade WM optimizer steps for a larger batch on speed alone: equal-window
comparisons can fit a worse world model. Validate eager math bitwise first,
then graph replay, and use paired learning runs because bf16 policy gradients
and run-to-run learning are noisy.

## Training

```python
learner = SuperMimicLearner(env, SuperMimicConfig(...), "runs/track", seed=0)
summary = learner.train(
    resume=None,  # or a path written by save()
    run=RunConfig(iterations=8000, log_every=50, checkpoint_every=2000),
    sink=SuperMimicLogger(env_name="G1", num_envs=env.num_envs, log_dir="runs/track"),
)
```

- **Seeding.** The learner draws every random number from torch's global
  generators. `seed=` seeds them right before the networks are built; seed the
  environment the same way for a reproducible run. Without `seed=` the learner
  never reseeds. An injected actor is built by the task before the learner, so
  the task seeds its initialization itself.
- **Process-wide state belongs to the application.** The learner does not touch
  TF32, cudnn or the RNG beyond `seed=`. The one exception is opt-in:
  `inductor_cpp_wrapper=True` sets torch's process-wide inductor switch before
  the first compile.
- **Devices.** The learner runs on the environment's device unless `device=`
  says otherwise. With a CPU environment and an accelerator learner (MPS) it
  works on a copy of the MDP and bridges tensors at the environment boundary.
- **The loop.** Each iteration collects `1 / utd` environment steps (accumulated
  so fractional ratios work), runs `wm_batches` world-model updates, then one
  policy update: a `horizon`-step imagination from replay starts, the
  survival-weighted objective and its gradient through the world model, the
  optimizer step and the EMA, then the critic's `critic_epochs x
  critic_minibatches` on lambda returns of the same rollout.
  `warmup_steps` collects transitions before the first update;
  `wm_only_iterations` trains only the world model at the start;
  `lr_schedule` is `cosine` (to 3 % of `lr` over `lr_decay_iters`) or
  `constant`.
- **Custom loops** call the step API directly: `collect(n_steps)`,
  `wm_update() -> (loss, last error)`, `policy_update() -> (policy loss, value
  loss, imagined reward, gradient norm, survival)`, all device scalars.
- **Checkpoints** are written every `checkpoint_every` iterations and at the
  end: `last.pt` with the optimizer state (for `resume=`) and
  `ckpt_<iteration>.pt` without it (for evaluation).
- **Sinks.** `train()` reports to a `TrainingSink`; `SilentSink` is the default
  and writes nothing. `SuperMimicLogger` is the reference sink: a Rich live
  panel, TensorBoard scalars and `train_log.csv` (one row per `log_every`
  iterations). The core writes checkpoints and nothing else.
- **Releasing graphs.** `learner.close()` frees the CUDA graphs now. The graphs
  hold bound methods of the learner, so a dropped learner is reclaimed by the
  cyclic collector at an arbitrary time; reclaiming a graph while another
  capture runs corrupts the CUDA context. Call it before dropping a learner in
  a process that keeps capturing (several learners in a row, tests).

### Settings

`SuperMimicConfig` is a frozen dataclass; every setting is validated at
construction.

| Group | Fields (defaults) |
| --- | --- |
| Replay and schedule | `buffer_steps` (1000), `utd` (0.4), `lr` (4e-4), `lr_schedule` (`cosine`), `lr_decay_iters` (250 000) |
| World model | `wm_hidden` ((2048, 2048, 2048)), `wm_window` (8), `wm_batches` (10), `wm_batch` (2048), `wm_opt` (`muon`) |
| Policy | `policy_hidden` ((2048, 1024, 512, 256)), `z_dim` (32), `horizon` (32), `imag_checkpoint` (False), `pi_batch` (4096), `pi_opt` (`muon`), `pi_ema` (0.0), `action_clip` (20.0), `action_noise_std` (0.0) |
| Critic | `critic_hidden` ((256, 128)), `critic_act` (`elu` or `silu`), `critic_epochs` (5), `critic_minibatches` (4), `no_critic` (False), `normalize_values` (True), `gamma` (0.99), `lam` (0.95) |
| Objective | `fail_penalty` (0.0): an actor-only imagined failure penalty |
| Loop | `warmup_steps` (0), `wm_only_iterations` (0) |
| Exams | `exam_start_iter`, `exam_frac` (0.0: off), `exam_share_ramp`, `exam_ramp_iters`; margin mode: `exam_margin` (False), `exam_clip_window`, `frontier_frac`, `fail_ema` |
| Precision and compilation | `amp` (`bf16` or `none`), `compile` (True) |
| Launch-overhead reductions | `critic_update` (`auto`), `wm_graph`, `policy_graph`, `optimizer_graph`, `collect_graph`, `stats_on_device` (all `None` = auto), `no_sync` (True), `inductor_cpp_wrapper` (False) |

The launch-overhead switches are tri-state: `None` follows the device (on for a
CUDA device, NVIDIA CUDA or ROCm, off anywhere else), `True` requires a CUDA
device and `False` forces the original path. None of them changes the update
math; each replay is bit-identical to the eager computation (the tests check
it). On ROCm the graphs run with two workarounds for the runtime of
`unisupermimic.training.graphs` (capture on the warm-up stream, no relaunch of
a graph whose previous replay is still in flight), and a graph above
`ROCM_GRAPH_NODE_BUDGET` stays eager.

- `critic_update`: `graph` captures the whole critic minibatch loop into one
  CUDA graph.
- `wm_graph`, `policy_graph`: the gradient step of the world model and of the
  policy (imagination rollout, objective, backward) from a graph with
  persistent inputs.
- `optimizer_graph`: the optimizer steps that follow those graphs as well,
  with the learning rate in device tensors. Needs Muon on both, both gradient
  graphs and `no_sync`.
- `collect_graph`: the learner's work around each `env.step` (observation,
  history, goal, normalizers, policy; then the world-model normalizers and the
  statistics). Needs the environment on the learner's device, `no_sync` and the
  device-side statistics.
- `stats_on_device`: the logging statistics accumulate on the device and are
  read once per `log_every` period instead of one host read per step.
- `no_sync`: normalizers freeze and non-finite policy gradients are zeroed on
  the device instead of branching on the host.

`RunConfig(iterations, log_every=50, checkpoint_every=2000)` holds the loop
controls, independent of the algorithm.

### Checkpoints

`learner.state_dict(optimizers=True)`, `load_state_dict(state)`, `save(path)`
and `load(path)` are the checkpoint API (`CHECKPOINT_FORMAT = 2`):

```text
format, algorithm            2, "supermimic"
config                       the SuperMimicConfig of the run
model_spec                   optional named architecture and resolved JSON configuration
task                         task_spec(mdp): codec/MDP dimensions and every enabled task hook
iteration, wall_time, sim_steps
models                       world_model, policy (the EMA when pi_ema > 0), policy_live, critic,
                             task_modules (only when the task declares learned_modules)
exploration                  exploration buffers (only when an exploration object is injected)
pi_avg_n_averaged            torch's EMA counter (full checkpoints with an EMA policy)
value_scale, ema_updates     the critic's running target scale; the EMA call count
optimizers                   world_model, policy, critic (full checkpoints only)
rng_state                    host/device generators (full checkpoints only)
replay                       optional replay buffer (`checkpoint_replay=True`)
saved_at
```

`load_state_dict` requires a checkpoint of this format trained on the same
task contract and, for resuming, with optimizers; a supplied `model_spec` must match exactly, and
a checkpoint carrying one requires an injected actor or actor factory. It rejects anything else
with a message that says what differs (`spec_mismatches(saved, task_spec(mdp))`
lists the leaves). A resumed run continues from the checkpoint's value scale
and EMA count. An evaluator that only deploys the policy has no learner to
load: it compares `checkpoint["task"]` with `task_spec(mdp)` of its own
environment the same way (the G1 application's `evaluate.check_task_contract`).
Checkpoints written before format 2 (the format-1 releases: flat `wm`, `pi`,
`critic`, `args`) are still read by the G1 application's evaluation through
`unisupermimic_g1...evaluate.policy_layout` and `deployed_policy_state`.

### Inference

`ActorRunner(actor, mdp, num_envs, device=None, action_clip=None)` is the
inference counterpart of the collection step: it keeps the `ObservationHistory`
(`restart`, `restart_rows` after a reset) and `act(record)` returns the
actions for a published `supermimic_state` record — no noise, no normalizer
updates. `ObservationHistory` is also what the learner uses.

## Development

From a checkout of this repository:

```bash
make check        # ruff, mypy, pyright over the library and the application
make check-docstrings   # the library's docstring gate (100 %)
make test         # unit tests; the CUDA-graph tests skip without an NVIDIA GPU
make test-all     # also the production backend tests of the application
```

The library's tests live in `tests/` on a small fake task (`tests/fakes.py`)
and on the downstream task shapes of `tests/test_task_shapes.py`, including an
arm/object pipeline with all seven hooks, each trained eagerly and replayed
from CUDA graphs bit for bit; the application's in
`tasks/tests/`. The library is layered into
three sub-packages, each importing only from the layers below it (a test pins
this): `unisupermimic.contracts` (what a task injects: `schema`, `codec`,
`geometry`, `mdp`, `env`), `unisupermimic.models` (`networks`, `optim`) and
`unisupermimic.training` (`learner`, `kernels`, `sink`, `replay`, `graphs`,
`logger`), beside the top-level `runtime`, `config` and `inference` modules. Modules import each
other through the `unisupermimic.` prefix only, so the package can move under
`unilab.rl.algos.supermimic` with a prefix rename when UniLab takes the
algorithm in.
