"""Three downstream task shapes the contract admits, trained end to end.

``ArmObjectEnv`` is the shape of a manipulation task: a fixed-base arm holding a
free body (a composite codec built from ``FloatingBaseCodec(0)``, with the state
``(joint_pos, joint_vel, object)``), a context, a task actor of its own, and an
environment that publishes no episode clock, extra keys of its own (tensors or
not) and its episode statistics on the steps that end an episode only.
``RetargetEnv`` is the shape of a retargeting task: one tensor state with its
own codec, no context anywhere, one observation frame, the goal-less default
policy, and auxiliary tensors that move with the imagined step.
``HistoryRetargetEnv`` adds an auxiliary tensor with axes of its own, an
observation history of ``(3, DIM)`` per environment that rolls forward with the
imagined landing state. All train eagerly on the CPU and, where CUDA graphs
exist, replay them bit for bit.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from torch import nn

from tests.fakes import (
    STATE_KEY,
    TRANSITION_KEY,
    FakeEnv,
    FakeState,
    make_config,
    make_exam_config,
    make_run,
)
from unisupermimic import (
    AR1,
    ActorRunner,
    FloatingBaseCodec,
    IterationReport,
    MdpBase,
    SilentSink,
    SuperMimicLearner,
    TensorSpec,
)
from unisupermimic.contracts import (
    aux_specs,
    replay_schema,
    state_batch_size,
    state_device,
    state_record_schema,
    state_rollout,
    state_slice,
    state_stack,
    state_stack_dim,
    task_spec,
    transition_record_schema,
)

SEED = 0
JOINTS, CONTEXT_DIM, ARM_EPISODE = 3, 4, 4
DIM, ACTION_DIM, RETARGET_EPISODE = 10, 4, 3

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

GRAPH_SWITCHES = {
    "wm_graph": False,
    "policy_graph": False,
    "optimizer_graph": False,
    "collect_graph": False,
}


# --- The manipulation shape -------------------------------------------------------------------


class ArmObjectCodec:
    """A fixed-base arm of scalar joints holding a free body: ``(joint_pos, joint_vel, object)``."""

    def __init__(self, num_joints: int = JOINTS) -> None:
        self.num_joints = num_joints
        self.object = FloatingBaseCodec(0)
        self.state_dim = 2 * num_joints + self.object.state_dim
        self.feature_dim = self.state_dim
        self.increment_dim = 2 * num_joints + self.object.increment_dim
        self.action_dim = num_joints
        self.error_floor = torch.cat((torch.full((2 * num_joints,), 1e-2), self.object.error_floor))

    def unflatten(self, value: torch.Tensor) -> tuple:
        """Split the flat state into the arm's two blocks and the body."""
        arm, body = value[..., : 2 * self.num_joints], value[..., 2 * self.num_joints :]
        return (
            arm[..., : self.num_joints],
            arm[..., self.num_joints :],
            self.object.unflatten(body),
        )

    def flatten(self, state: tuple) -> torch.Tensor:
        """Serialize the three blocks."""
        joint_pos, joint_vel, body = state
        return torch.cat((joint_pos, joint_vel, self.object.flatten(body)), -1)

    def features(self, state: tuple) -> torch.Tensor:
        """The blocks as they are: the arm's joints and the body's invariant features."""
        joint_pos, joint_vel, body = state
        return torch.cat((joint_pos, joint_vel, self.object.features(body)), -1)

    def increments(self, state: tuple, next_state: tuple) -> torch.Tensor:
        """Joint differences, then the body's frame-local increments."""
        joint_pos, joint_vel, body = state
        next_pos, next_vel, next_body = next_state
        return torch.cat(
            (next_pos - joint_pos, next_vel - joint_vel, self.object.increments(body, next_body)),
            -1,
        )

    def targets(self, state: tuple, next_state: tuple) -> torch.Tensor:
        """Plain increments."""
        return self.increments(state, next_state)

    def integrate(self, state: tuple, target: torch.Tensor, action: torch.Tensor) -> tuple:
        """Add the increments; ``action`` is the body's to ignore."""
        joint_pos, joint_vel, body = state
        d_pos, d_vel, d_body = target.split(
            (self.num_joints, self.num_joints, self.object.increment_dim), -1
        )
        return (joint_pos + d_pos, joint_vel + d_vel, self.object.integrate(body, d_body, action))

    def error(self, predicted: tuple, target: tuple) -> torch.Tensor:
        """The error of each block, in the target layout."""
        pos, vel, body = predicted
        target_pos, target_vel, target_body = target
        return torch.cat(
            (pos - target_pos, vel - target_vel, self.object.error(body, target_body)), -1
        )

    def spec(self) -> dict:
        """The joint count and the body codec."""
        return {
            "type": "arm_object",
            "num_joints": self.num_joints,
            "object": self.object.spec(),
        }


class ArmObjectMdp(MdpBase):
    """The heads of the contact task: the context is privileged input, the reward is in the state."""

    uses_previous_action = True
    context_dim = CONTEXT_DIM
    history_length = 2

    def __init__(self, num_joints: int = JOINTS) -> None:
        self.codec = ArmObjectCodec(num_joints)
        self.obs_dim = self.codec.feature_dim + CONTEXT_DIM + num_joints

    def observe(self, state, previous_action, context, aux) -> torch.Tensor:
        """Features, context and the previous action."""
        assert previous_action is not None
        del aux
        return torch.cat((self.codec.features(state), context, previous_action), -1)

    def normalize_context(self, context: torch.Tensor) -> torch.Tensor:
        """Squash the context."""
        return torch.tanh(context)

    def reward(self, state, aux, action, previous_action) -> torch.Tensor:
        """Reaching the body with the first joint, cheaply."""
        assert previous_action is not None
        del aux
        joint_pos, _, body = state
        reach = torch.exp(-(joint_pos[..., :1] - body[0][..., :1]).square().mean(-1))
        return reach - 0.01 * (action - previous_action).square().mean(-1)

    def critic_features(self, state, aux, normalized_context) -> torch.Tensor:
        """Features and the normalized context."""
        del aux
        return torch.cat((self.codec.features(state), normalized_context), -1)


class SmallActor(nn.Module):
    """A task's own actor: a two-layer MLP without input normalizers that ignores the goal."""

    def __init__(self, obs_dim: int, hist: int, action_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim * hist, 16), nn.Tanh(), nn.Linear(16, action_dim)
        )

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor | None) -> torch.Tensor:
        """The action of the flattened history."""
        del goal
        return self.net(obs_hist.flatten(-2))


class ArmObjectEnv:
    """A toy contact task: the joints follow the action and the body follows the arm."""

    label = "arm_object"

    def __init__(self, num_envs: int = 4, device: str | torch.device = "cpu") -> None:
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.mdp = ArmObjectMdp()
        self.context = torch.linspace(-1.0, 1.0, CONTEXT_DIM, device=device).repeat(num_envs, 1)
        self.steps = torch.zeros(num_envs, dtype=torch.int64, device=device)
        self.rest = self._pack(
            torch.zeros(num_envs, JOINTS, device=device),
            torch.zeros(num_envs, JOINTS, device=device),
            torch.zeros(num_envs, 3, device=device),
            torch.zeros(num_envs, 3, device=device),
        )
        self.state: FakeState | None = None

    def _pack(self, joint_pos, joint_vel, position, lin_vel) -> tuple:
        """The state tuple: the arm's joints and the free body's six-tuple (no joints)."""
        rotation = torch.eye(3, device=self.device).expand(self.num_envs, -1, -1)
        none = torch.zeros(self.num_envs, 0, device=self.device)
        body = (position, rotation, lin_vel, torch.zeros_like(lin_vel), none, none)
        return (joint_pos, joint_vel, body)

    @property
    def supermimic_mdp(self) -> ArmObjectMdp:
        """The task's heads."""
        return self.mdp

    def _state(self, reward, terminated, info) -> FakeState:
        """A state with empty observations and truncations."""
        return FakeState(
            obs={},
            reward=reward,
            terminated=terminated,
            truncated=torch.zeros(self.num_envs, dtype=torch.bool, device=self.device),
            info=info,
        )

    def _record(self, state, previous_action) -> dict:
        """The current-state record: no episode clock, and keys of the environment's own."""
        return {
            "s": self.mdp.codec.flatten(state),
            "xi": self.context,
            "a_prev": previous_action,
            "object_pos": state[2][0].clone(),
            "label": self.label,
            "meta": {"episode": ARM_EPISODE},
        }

    def init_state(self) -> FakeState:
        """Every environment on its rest state, at the start of an episode."""
        self.steps.zero_()
        previous = torch.zeros(self.num_envs, JOINTS, device=self.device)
        self.state = self._state(
            torch.zeros(self.num_envs, device=self.device),
            torch.zeros(self.num_envs, dtype=torch.bool, device=self.device),
            {STATE_KEY: self._record(self.rest, previous)},
        )
        return self.state

    def step(self, actions: torch.Tensor) -> FakeState:
        """One control step, with an auto-reset of the environments whose episode ended."""
        assert self.state is not None
        current = self.state.info[STATE_KEY]
        joint_pos, joint_vel, body = self.mdp.codec.unflatten(current["s"])
        next_pos = joint_pos + 0.1 * actions
        next_vel = 0.9 * joint_vel + 0.1 * actions
        next_lv = 0.9 * body[2] + 0.05 * next_vel[..., :1]
        next_p = body[0] + 0.02 * next_lv
        landed = self._pack(next_pos, next_vel, next_p, next_lv)
        self.steps = self.steps + 1
        done = self.steps >= ARM_EPISODE
        reward = self.mdp.reward(landed, {}, actions, current["a_prev"])
        transition = {
            "s": current["s"].clone(),
            "s1": self.mdp.codec.flatten(landed),
            "a": actions.clone(),
            "a_prev": current["a_prev"].clone(),
            "xi": self.context.clone(),
            "r": reward,
            "done": done,
        }
        if bool(done.any()):
            # Episode statistics come with the steps that end one, and only there.
            length = torch.where(done, self.steps.float(), torch.zeros_like(reward))
            transition["ep_len"] = length
            transition["ep_ret_norm"] = torch.where(
                done, reward / (length * self.mdp.max_step_reward), torch.zeros_like(reward)
            )
        ended = done.unsqueeze(-1)
        landed = self._pack(
            torch.where(ended, self.rest[0], landed[0]),
            torch.where(ended, self.rest[1], landed[1]),
            torch.where(ended, self.rest[2][0], landed[2][0]),
            torch.where(ended, self.rest[2][2], landed[2][2]),
        )
        self.steps = torch.where(done, torch.zeros_like(self.steps), self.steps)
        previous = torch.where(ended, torch.zeros_like(actions), actions)
        self.state = self._state(
            reward,
            done,
            {STATE_KEY: self._record(landed, previous), TRANSITION_KEY: transition},
        )
        return self.state


# --- The manipulation shape with every downstream hook ---------------------------------------


class PipelineCodec(ArmObjectCodec):
    """A codec with derived error channels and its own output denormalization law."""

    def __init__(self) -> None:
        super().__init__()
        self.error_dim = self.increment_dim + JOINTS
        self.error_floor = torch.cat((self.error_floor, torch.full((JOINTS,), 1e-2)))

    def increments(self, state, next_state):
        """Add a derived joint-velocity error group beyond the predicted target layout."""
        _, velocity, _ = state
        _, next_velocity, _ = next_state
        return torch.cat((super().increments(state, next_state), next_velocity - velocity), -1)

    def targets(self, state, next_state):
        """Keep the original, narrower regression target."""
        return ArmObjectCodec.increments(self, state, next_state)

    def error(self, predicted, target):
        """Score both the predicted-state error and the derived velocity group."""
        return torch.cat((super().error(predicted, target), predicted[1] - target[1]), -1)

    def denormalize(self, prediction, mean, std):
        """The fake downstream's scale-only law with a per-channel floor."""
        del mean
        return prediction * std.clamp(min=0.05)


class PipelineMdp(ArmObjectMdp):
    """An arm/object MDP with a controller, learned object code and structured actor input."""

    def __init__(self) -> None:
        super().__init__()
        self.codec = PipelineCodec()
        self.object_code = nn.Linear(CONTEXT_DIM, 2, bias=False)

    @property
    def aux_schema(self) -> dict[str, TensorSpec]:
        """The carried PD-like controller state and a per-frame reference action."""
        return {
            "control": TensorSpec((JOINTS,), torch.float32),
            "reference": TensorSpec((JOINTS,), torch.float32),
        }

    def advance_aux(self, aux, *, next_state=None, action=None) -> dict:
        """Carry the controller and reference through the imagined transition."""
        del next_state, action
        return dict(aux)

    def dynamics_action(self, state, actor_output, aux):
        """Filter the residual actor output, then add the reference action."""
        del state
        control = 0.8 * aux["control"] + 0.2 * actor_output
        return control + aux["reference"], {"control": control, "reference": aux["reference"]}

    def wm_features(self, state, action, normalized_context, aux):
        """Add the controller state and learned object code to the default input."""
        return torch.cat(
            (
                self.codec.features(state),
                action,
                normalized_context,
                self.object_code(normalized_context),
                aux["control"],
            ),
            -1,
        )

    @property
    def learned_modules(self):
        """The object code belongs to the task but is trained by the WM optimizer."""
        return {"object_code": self.object_code}

    def extra_updates(self):
        """One task-owned fit/report hook after the policy update."""
        return (self.object_update,)

    def object_update(self):
        """Report a task-specific scalar without taking over the learner's loop."""
        return {"object_code_norm": self.object_code.weight.square().mean().detach()}


class PipelineActor(nn.Module):
    """An aux-aware actor whose normalizer update also receives the structured input."""

    uses_aux = True

    def __init__(self, obs_dim: int, hist: int, action_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim * hist + action_dim, 16), nn.Tanh(), nn.Linear(16, action_dim)
        )
        self.normalizer_shapes = []

    def forward(self, obs_hist, goal, aux):
        """Read the reference action beside the observation history."""
        del goal
        return self.net(torch.cat((obs_hist.flatten(-2), aux["reference"]), -1))

    def update_normalizers(self, obs, goal, aux):
        """Record the real batch shapes seen by the task-owned normalizer hook."""
        del goal
        self.normalizer_shapes.append((tuple(obs.shape), tuple(aux["reference"].shape)))


class AuxAR1(AR1):
    """AR(1) exploration that also reads the step's reference action."""

    uses_aux = True

    def forward(self, actor_output, aux):
        """Use aux alongside the stateful noise process."""
        return super().forward(actor_output) + 0.01 * aux["reference"]


class PipelineEnv(ArmObjectEnv):
    """The arm/object environment publishing the pipeline's controller and reference aux."""

    def __init__(self, num_envs: int = 4, device: str | torch.device = "cpu") -> None:
        super().__init__(num_envs, device)
        self.mdp = PipelineMdp()
        self.control = torch.zeros(num_envs, JOINTS, device=device)
        self.reference = torch.full((num_envs, JOINTS), 0.05, device=device)

    def _record(self, state, previous_action):
        """Add the structured per-step actor and controller inputs."""
        return {
            **super()._record(state, previous_action),
            "control": self.control.clone(),
            "reference": self.reference.clone(),
        }

    def step(self, actions):
        """Publish the pre-step aux and advance the real controller like the imagined one."""
        previous_control = self.control.clone()
        next_control = actions - self.reference
        self.control = next_control
        state = super().step(actions)
        transition = state.info[TRANSITION_KEY]
        transition["control"] = previous_control
        transition["reference"] = self.reference.clone()
        self.control = torch.where(
            transition["done"].unsqueeze(-1), torch.zeros_like(next_control), next_control
        )
        state.info[STATE_KEY]["control"] = self.control.clone()
        return state


# --- The retargeting shape --------------------------------------------------------------------


class RetargetCodec:
    """One flat tensor of ``dim`` features: increments are differences, integration is a sum."""

    def __init__(self, dim: int = DIM, action_dim: int = ACTION_DIM) -> None:
        self.dim, self.action_dim = dim, action_dim
        self.state_dim = self.feature_dim = self.increment_dim = dim
        self.error_floor = torch.full((dim,), 1e-2)

    def flatten(self, state: torch.Tensor) -> torch.Tensor:
        """The state is its serialization."""
        return state

    def unflatten(self, value: torch.Tensor) -> torch.Tensor:
        """The serialization is the state."""
        return value

    def features(self, state: torch.Tensor) -> torch.Tensor:
        """The state is its features."""
        return state

    def increments(self, state: torch.Tensor, next_state: torch.Tensor) -> torch.Tensor:
        """The difference."""
        return next_state - state

    def targets(self, state: torch.Tensor, next_state: torch.Tensor) -> torch.Tensor:
        """Plain increments."""
        return self.increments(state, next_state)

    def integrate(self, state: torch.Tensor, target: torch.Tensor, action: torch.Tensor):
        """Add the increment; ``action`` is already in it."""
        del action
        return state + target

    def error(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """The difference."""
        return predicted - target

    def spec(self) -> dict:
        """The width."""
        return {"type": "retarget", "dim": self.dim}


class RetargetMdp(MdpBase):
    """Retargeting heads: the auxiliary phase moves with the imagined step itself."""

    aux_advance_reads_step = True

    def __init__(self) -> None:
        self.codec = RetargetCodec()
        self.step_reads: list[tuple[int, int]] = []
        self.last_step: tuple[torch.Tensor, torch.Tensor] | None = None

    @property
    def aux_schema(self) -> dict[str, TensorSpec]:
        """One scalar per step."""
        return {"phase": TensorSpec((), torch.float32)}

    def advance_aux(self, aux, *, next_state=None, action=None) -> dict:
        """The phase after the imagined step: it moves with the landing state and the action."""
        if next_state is None or action is None:
            return {"phase": aux["phase"] + 1.0}
        self.step_reads.append((next_state.shape[0], action.shape[0]))
        self.last_step = (next_state.detach().clone(), action.detach().clone())
        moved = (next_state[:, : action.shape[-1]] - action).square().mean(-1)
        return {"phase": aux["phase"] + moved}

    def add_noise(self, obs: torch.Tensor) -> torch.Tensor:
        """Cheap sensor noise."""
        return obs + 0.01 * torch.randn_like(obs)

    def reward(self, state, aux, action, previous_action) -> torch.Tensor:
        """Tracking the action, with a phase gate."""
        del previous_action
        tracking = torch.exp(-(state[:, : action.shape[-1]] - action).square().mean(-1))
        return tracking * (0.5 + 0.5 * torch.cos(aux["phase"]))

    def critic_features(self, state, aux, normalized_context) -> torch.Tensor:
        """The state and the phase."""
        del normalized_context
        return torch.cat((state, aux["phase"].unsqueeze(-1)), -1)


class RetargetEnv:
    """A toy retargeting task: the state drifts toward the action and the phase advances."""

    def __init__(self, num_envs: int = 8, device: str | torch.device = "cpu") -> None:
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.mdp = RetargetMdp()
        self.rest = torch.zeros(num_envs, DIM, device=device)
        self.steps = torch.zeros(num_envs, dtype=torch.int64, device=device)
        self.state: FakeState | None = None

    @property
    def supermimic_mdp(self) -> RetargetMdp:
        """The task's heads."""
        return self.mdp

    def _record(self, features, phase) -> dict:
        """The current-state record: the state and the phase, nothing else."""
        return {"s": features, "phase": phase}

    def _state(self, reward, terminated, info) -> FakeState:
        """A state with empty observations and truncations."""
        return FakeState(
            obs={},
            reward=reward,
            terminated=terminated,
            truncated=torch.zeros(self.num_envs, dtype=torch.bool, device=self.device),
            info=info,
        )

    def init_state(self) -> FakeState:
        """Every environment on its rest state, at the start of an episode."""
        self.steps.zero_()
        self.state = self._state(
            torch.zeros(self.num_envs, device=self.device),
            torch.zeros(self.num_envs, dtype=torch.bool, device=self.device),
            {
                STATE_KEY: self._record(
                    self.rest.clone(), torch.zeros(self.num_envs, device=self.device)
                )
            },
        )
        return self.state

    def enable_supermimic_exams(self, num_rows: int) -> None:
        """The exam rows restart on their rest state."""
        assert self.state is not None
        record = self.state.info[STATE_KEY]
        record["s"][-num_rows:] = self.rest[-num_rows:]
        record["phase"][-num_rows:] = 0.0

    def step(self, actions: torch.Tensor) -> FakeState:
        """One control step, with an auto-reset of the environments whose episode ended."""
        assert self.state is not None
        current = self.state.info[STATE_KEY]
        extra = torch.zeros(
            self.num_envs, DIM - 2 * ACTION_DIM, device=self.device, dtype=actions.dtype
        )
        landed = current["s"] + 0.1 * torch.cat((actions, actions, extra), -1)
        phase = current["phase"] + 0.1
        self.steps = self.steps + 1
        done = self.steps >= RETARGET_EPISODE
        reward = self.mdp.reward(landed, {"phase": phase}, actions, None)
        transition = {
            "s": current["s"].clone(),
            "s1": landed.clone(),
            "a": actions.clone(),
            "phase": current["phase"].clone(),
            "r": reward,
            "done": done,
        }
        landed = torch.where(done.unsqueeze(-1), self.rest, landed)
        self.steps = torch.where(done, torch.zeros_like(self.steps), self.steps)
        self.state = self._state(
            reward,
            done,
            {
                STATE_KEY: self._record(landed, torch.where(done, torch.zeros_like(phase), phase)),
                TRANSITION_KEY: transition,
            },
        )
        return self.state


# --- The retargeting shape with an auxiliary tensor of its own shape --------------------------


class HistoryRetargetMdp(RetargetMdp):
    """``RetargetMdp`` whose auxiliary tensors also carry an observation history.

    A tracking task whose actor reads a history of past states publishes it as an
    auxiliary tensor (a downstream hand/object task sends three-frame object, robot
    and target histories this way). ``history`` is ``(3, DIM)`` per environment and
    rolls forward with the imagined landing state; its newest frame is always the
    row's own state, which is how the tests check the row alignment.
    """

    FRAMES = 3

    def __init__(self) -> None:
        super().__init__()
        self.critic_aux_shapes: list[tuple[int, ...]] = []
        self.critic_aux_aligned: list[torch.Tensor] = []

    @property
    def aux_schema(self) -> dict[str, TensorSpec]:
        """The scalar phase and the ``(3, DIM)`` history."""
        return {**super().aux_schema, "history": TensorSpec((self.FRAMES, DIM), torch.float32)}

    def advance_aux(self, aux, *, next_state=None, action=None) -> dict:
        """The phase as above; the history drops its oldest frame and takes the landing state."""
        moved = super().advance_aux(aux, next_state=next_state, action=action)
        newest = aux["history"][:, -1:] if next_state is None else next_state[:, None, :]
        moved["history"] = torch.cat((aux["history"][:, 1:], newest), 1)
        return moved

    def critic_features(self, state, aux, normalized_context) -> torch.Tensor:
        """The state, the phase and the flattened history: one row per state, shapes intact."""
        del normalized_context
        history = aux["history"]
        assert history.shape == (*state.shape[:-1], self.FRAMES, DIM), (history.shape, state.shape)
        self.critic_aux_shapes.append(tuple(history.shape))
        # A device flag, not an ``assert``: the head also runs inside the captured policy
        # graph, where a tensor may not be read on the host.
        self.critic_aux_aligned.append((history[..., -1, :] == state).all())
        return torch.cat((state, aux["phase"][..., None], history.flatten(-2)), -1)


class HistoryRetargetEnv(RetargetEnv):
    """``RetargetEnv`` publishing the observation history beside the phase."""

    def __init__(self, num_envs: int = 8, device: str | torch.device = "cpu") -> None:
        super().__init__(num_envs, device)
        self.mdp = HistoryRetargetMdp()

    def _repeated(self, features) -> torch.Tensor:
        """A fresh episode's history: the state in every frame."""
        return features[:, None, :].expand(-1, self.mdp.FRAMES, -1).clone()

    def _record(self, features, phase, history=None) -> dict:
        """The retarget record plus the history, which a fresh episode fills with its state."""
        if history is None:
            history = self._repeated(features)
        return {**super()._record(features, phase), "history": history}

    def enable_supermimic_exams(self, num_rows: int) -> None:
        """The exam rows restart on their rest state, history included."""
        super().enable_supermimic_exams(num_rows)
        self.state.info[STATE_KEY]["history"][-num_rows:] = self._repeated(self.rest[-num_rows:])

    def step(self, actions: torch.Tensor) -> FakeState:
        """The retarget step, with the history of the step's start on its transition."""
        assert self.state is not None
        history = self.state.info[STATE_KEY]["history"]
        state = super().step(actions)
        transition = state.info[TRANSITION_KEY]
        rolled = torch.cat((history[:, 1:], transition["s1"][:, None]), 1)
        fresh = self.rest[:, None, :].expand(-1, self.mdp.FRAMES, -1)
        transition["history"] = history.clone()
        state.info[STATE_KEY]["history"] = torch.where(
            transition["done"][:, None, None], fresh, rolled
        )
        return state


# --- Shared helpers ---------------------------------------------------------------------------


class _Reports(SilentSink):
    """A sink that keeps the iteration reports."""

    def __init__(self) -> None:
        self.reports: list[IterationReport] = []

    def on_iteration(self, report: IterationReport) -> None:
        """Keep the report."""
        self.reports.append(report)


def _leaves(state) -> list[torch.Tensor]:
    return (
        [state]
        if isinstance(state, torch.Tensor)
        else [leaf for value in state.values() for leaf in _leaves(value)]
        if isinstance(state, dict)
        else [leaf for item in state for leaf in _leaves(item)]
    )


def _layouts() -> dict:
    base = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4)
    return {
        "tensor": base.reshape(2, 12),
        "nested": (base[:, 0], (base[:, 1], base[:, 2])),
        "mapping": {"a": base[:, 0], "b": {"c": base[:, 1], "d": base[:, 2]}},
    }


def _assert_same_training(expected: SuperMimicLearner, actual: SuperMimicLearner) -> None:
    """Everything training moves, bit for bit: the networks, their averages and the buffer."""
    for name in ("actor_module", "pi_avg", "wm", "critic", "_learned_modules"):
        reference_module, module = getattr(expected, name), getattr(actual, name)
        assert (reference_module is None) == (module is None)
        if reference_module is not None:
            for reference, value in zip(
                reference_module.state_dict().values(), module.state_dict().values(), strict=True
            ):
                torch.testing.assert_close(value, reference, rtol=0, atol=0)
    assert actual.buffer.ptr == expected.buffer.ptr
    for key, reference in expected.buffer.data.items():
        torch.testing.assert_close(actual.buffer.data[key], reference, rtol=0, atol=0)


# --- Tests ------------------------------------------------------------------------------------


@pytest.mark.parametrize("layout", ["tensor", "nested", "mapping"])
def test_state_helpers_follow_the_state_layout(layout) -> None:
    state, again = _layouts()[layout], _layouts()[layout]
    leaves, other_leaves = _leaves(state), _leaves(again)
    assert state_batch_size(state) == 2 and state_device(state).type == "cpu"

    def same(actual, expected) -> bool:
        return all(
            torch.equal(value, reference) for value, reference in zip(_leaves(actual), expected)
        )

    assert same(state_slice(state, 1, 2), [leaf[1:2] for leaf in leaves])
    assert same(
        state_stack([state, again]),
        [torch.stack([leaf, other]).flatten(0, 1) for leaf, other in zip(leaves, other_leaves)],
    )
    assert same(
        state_stack_dim([state, again], 1),
        [torch.stack([leaf, other], 1) for leaf, other in zip(leaves, other_leaves)],
    )
    assert same(
        state_rollout(state, [again, again]),
        [
            torch.cat((leaf.unsqueeze(0), torch.stack([other, other])), 0).flatten(0, 1)
            for leaf, other in zip(leaves, other_leaves)
        ],
    )
    with pytest.raises(TypeError, match="a state is a tensor"):
        state_slice((1,), 0, 1)
    with pytest.raises(TypeError, match=r"\(empty\)"):
        state_batch_size({})


def _pipeline_learner(env, config, path, *, exploration=True):
    """Build the hooked task with its own aux actor and optional AR(1) process."""
    actor = PipelineActor(env.mdp.obs_dim, env.mdp.history_length, JOINTS)
    process = AuxAR1(0.5, torch.full((JOINTS,), 0.1)) if exploration else None
    return SuperMimicLearner(env, config, path, seed=SEED, actor=actor, exploration=process)


def test_downstream_pipeline_uses_every_task_hook_and_roundtrips(tmp_path) -> None:
    config = make_config(pi_opt="adam", utd=0.25, critic_act="silu")
    env = PipelineEnv()
    learner = _pipeline_learner(env, config, tmp_path / "run")
    assert learner.wm.in_dim == env.mdp.codec.feature_dim + JOINTS + CONTEXT_DIM + 2 + JOINTS
    assert learner.wm.inc_norm.mean.numel() == learner.wm.out_dim + JOINTS
    assert isinstance(learner.critic.net[1], nn.SiLU)
    initial_code = env.mdp.object_code.weight.detach().clone()
    reports = _Reports()
    assert learner.train(run=make_run(iterations=3), sink=reports)["completed"]
    assert not torch.equal(initial_code, env.mdp.object_code.weight)
    assert learner.actor.normalizer_shapes
    assert all(report.metrics["object_code_norm"] >= 0 for report in reports.reports)
    assert reports.reports[-1].period is not None
    assert "object_code_norm" in reports.reports[-1].period.metric_means
    assert {"control", "reference"} <= set(learner.buffer.window_fields)
    window = learner.buffer.gather_windows(torch.tensor([0]), torch.tensor([0]), config.wm_window)
    assert window["s"].shape[:2] == (1, config.wm_window)
    torch.testing.assert_close(
        window["r"][0], learner.buffer.data["r"][: config.wm_window, 0], rtol=0, atol=0
    )
    assert "r" not in learner.buffer.sample_windows(1, config.wm_window)
    assert learner.critic_value_scale[0] is learner._v_mean
    assert learner.critic_value_scale[1] is learner._v_std

    path = learner.save()
    restored = _pipeline_learner(PipelineEnv(), config, tmp_path / "restored")
    restored.load(path)
    torch.testing.assert_close(
        restored._learned_modules["object_code"].weight,
        learner._learned_modules["object_code"].weight,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        restored.exploration.state, learner.exploration.state, rtol=0, atol=0
    )
    without_hooks = SuperMimicLearner(
        PipelineEnv(),
        config,
        tmp_path / "without",
        actor=PipelineActor(env.mdp.obs_dim, env.mdp.history_length, JOINTS),
    )
    with pytest.raises(ValueError, match="another task contract"):
        without_hooks.load(path)
    wrong_critic = _pipeline_learner(
        PipelineEnv(), replace(config, critic_act="elu"), tmp_path / "wrong-critic"
    )
    with pytest.raises(ValueError, match="different algo.critic_act"):
        wrong_critic.load(path)


def test_imagined_step_checkpointing_preserves_training(tmp_path) -> None:
    learners = []
    for enabled in (False, True):
        config = make_config(imag_checkpoint=enabled)
        learner = SuperMimicLearner(FakeEnv(), config, tmp_path / str(enabled), seed=SEED)
        torch.manual_seed(SEED)
        assert learner.train(run=make_run(iterations=2))["completed"]
        learners.append(learner)
    _assert_same_training(learners[0], learners[1])


def test_arm_object_trains_on_its_own_clock_actor_and_records(tmp_path) -> None:
    env = ArmObjectEnv()
    mdp = env.supermimic_mdp
    assert list(state_record_schema(mdp)) == ["s", "xi", "a_prev"]
    assert list(transition_record_schema(mdp)) == ["s", "s1", "a", "a_prev", "xi", "r", "done"]
    assert aux_specs(mdp) == {} and mdp.goal_dim == 0
    assert task_spec(mdp)["num_joints"] == JOINTS

    actor = SmallActor(mdp.obs_dim, mdp.history_length, JOINTS)
    # Four collect steps per iteration (``utd`` is updates per step): one episode.
    config = make_config(pi_opt="adam", utd=0.25)
    learner = SuperMimicLearner(env, config, tmp_path, seed=SEED, actor=actor)
    assert learner._ep_step is not None  # no clock published: the learner counts the steps
    assert not hasattr(learner.actor, "update_normalizers")
    learner.collect(1)
    # The first step of an episode starts a fresh history.
    torch.testing.assert_close(learner.obs_hist[:, 0], learner.obs_hist[:, 1], rtol=0, atol=0)
    learner.collect(ARM_EPISODE - 1)
    assert learner.obs_hist[:, 0].ne(learner.obs_hist[:, 1]).any()
    assert learner._ep_step.tolist() == [0] * env.num_envs
    torch.testing.assert_close(
        learner.buffer.data["ep_step"][:ARM_EPISODE].T.float(),
        torch.arange(ARM_EPISODE, dtype=torch.float32).expand(env.num_envs, -1),
    )

    reports = _Reports()
    run = make_run(iterations=12, log_every=4, checkpoint_every=1)
    summary = learner.train(run=run, sink=reports)
    assert summary["completed"]
    # The statistics that arrive with the steps that end an episode were kept: every
    # episode of the period lasted the full length.
    assert summary["ep_len"] == pytest.approx(ARM_EPISODE)
    for report in reports.reports:
        if report.period is not None:
            assert report.period.collect_means["ep_len"] == pytest.approx(ARM_EPISODE)

    # A checkpoint round-trips on the same contract.
    path = learner.save()
    fresh = SuperMimicLearner(ArmObjectEnv(), config, tmp_path / "fresh", actor=actor)
    fresh.load(path)
    for name, value in fresh.actor_module.state_dict().items():
        torch.testing.assert_close(value, learner.actor_module.state_dict()[name], rtol=0, atol=0)

    # Inference reads the record with the environment's own keys.
    env.init_state()
    record = env.state.info[STATE_KEY]
    runner = ActorRunner(actor, mdp, env.num_envs)
    runner.restart(record)
    assert runner.act(record).shape == (4, JOINTS)
    runner.restart_rows(record, torch.tensor([0, 2]))


def test_retarget_trains_on_a_tensor_state_with_a_step_aware_aux(tmp_path) -> None:
    env = RetargetEnv()
    mdp = env.supermimic_mdp
    for schema in (state_record_schema(mdp), transition_record_schema(mdp), replay_schema(mdp)):
        assert "xi" not in schema
    spec = task_spec(mdp)
    assert (spec["context_dim"], spec["goal_dim"], spec["history_length"]) == (0, 0, 1)

    learner = SuperMimicLearner(env, make_exam_config(pi_batch=7), tmp_path, seed=SEED)
    assert learner.actor.enc is None and learner._has_context is False  # the goal-less policy
    learner.collect(1)
    assert learner.obs_hist.shape == (env.num_envs, 1, DIM)
    assert learner.buffer.window_fields == ("s", "s1", "a", "phase", "done")

    reports = _Reports()
    run = make_run(iterations=3, log_every=1, checkpoint_every=1)
    assert learner.train(run=run, sink=reports)["completed"]
    assert learner._exam_rows == 4  # half of the eight worlds
    # The step-aware auxiliary tensors got the imagined landing state and the action,
    # at the imagination and at the exam worlds' landing state.
    assert (7, 7) in mdp.step_reads and (4, 4) in mdp.step_reads
    assert all(rows == actions for rows, actions in mdp.step_reads)
    # No episode statistics: the task publishes none, and the report says so.
    assert [report.collect["ep_len"] for report in reports.reports] == [None] * 3

    # A checkpoint round-trips on the same contract, and inference reads the bare record.
    path = learner.save()
    fresh = SuperMimicLearner(RetargetEnv(), make_exam_config(pi_batch=7), tmp_path / "fresh")
    fresh.load(path)
    env.init_state()
    record = env.state.info[STATE_KEY]
    runner = ActorRunner(fresh.pi_avg.module, mdp, env.num_envs)
    runner.restart(record)
    assert runner.act(record).shape == (8, ACTION_DIM)


def test_retarget_trains_with_an_auxiliary_tensor_of_its_own_shape(tmp_path) -> None:
    frames = HistoryRetargetMdp.FRAMES
    env = HistoryRetargetEnv()
    mdp = env.supermimic_mdp
    spec = {"shape": [frames, DIM], "dtype": "torch.float32"}
    assert replay_schema(mdp)["history"] == TensorSpec((frames, DIM), torch.float32)
    assert task_spec(mdp)["aux"]["history"] == spec

    # The critic was sized on the state record's history: one per environment.
    learner = SuperMimicLearner(env, make_exam_config(pi_batch=7), tmp_path, seed=SEED)
    assert mdp.critic_aux_shapes == [(env.num_envs, frames, DIM)]
    assert learner.critic.norm.mean.numel() == DIM + 1 + frames * DIM
    learner.collect(2)
    assert learner.buffer.data["history"].shape == (
        learner.buffer.steps,
        env.num_envs,
        frames,
        DIM,
    )
    # The exam rows restart on their rest state, history included.
    record = env.state.info[STATE_KEY]
    rest = env.rest[-4:, None, :].expand(-1, frames, -1)
    assert record["history"][-4:].ne(rest).any()
    env.enable_supermimic_exams(4)
    assert torch.equal(env.state.info[STATE_KEY]["history"][-4:], rest)
    mdp.critic_aux_shapes.clear()

    assert learner.train(run=make_run(iterations=2, log_every=1, checkpoint_every=1))["completed"]
    # Every critic input of the rollouts carried one history per imagined state (the
    # ``horizon + 1`` states of each start), each aligned with its state; a flattened
    # batch would have handed the head one vector over all of them.
    rows = (learner.config.horizon + 1) * learner.config.pi_batch
    assert (rows, frames, DIM) in mdp.critic_aux_shapes
    assert all(shape[1:] == (frames, DIM) for shape in mdp.critic_aux_shapes)
    assert all(aligned.item() for aligned in mdp.critic_aux_aligned)


@needs_cuda
@pytest.mark.parametrize(
    ("make_env", "exams", "pi_opt"),
    [
        (ArmObjectEnv, False, "adam"),
        (PipelineEnv, False, "adam"),
        (RetargetEnv, True, "muon"),
        (HistoryRetargetEnv, True, "muon"),
    ],
    ids=["arm_object", "pipeline_hooks", "retarget", "retarget_history_aux"],
)
def test_downstream_shapes_replay_the_cuda_graphs_bitwise(
    tmp_path, make_env, exams, pi_opt
) -> None:
    # Eight collect steps per iteration (``utd`` is updates per step).
    base = replace(
        make_exam_config(pi_batch=7) if exams else make_config(), pi_opt=pi_opt, utd=0.125
    )
    if make_env is PipelineEnv:
        base = replace(base, imag_checkpoint=True, horizon=24, pi_batch=64, critic_act="silu")
    configurations = (
        ("eager", replace(base, critic_update="eager", stats_on_device=True, **GRAPH_SWITCHES)),
        ("graph", replace(base, stats_on_device=True)),
    )
    run = make_run(iterations=6, log_every=6, checkpoint_every=1000)
    trained = []
    for name, config in configurations:
        if make_env is PipelineEnv:
            torch.manual_seed(SEED)
        env = make_env(device="cuda")
        actor = None
        exploration = None
        if issubclass(make_env, ArmObjectEnv):
            # The task builds its own actor, so it seeds it itself.
            torch.manual_seed(SEED)
            actor_type = PipelineActor if make_env is PipelineEnv else SmallActor
            actor = actor_type(env.mdp.obs_dim, env.mdp.history_length, JOINTS)
            if make_env is PipelineEnv:
                exploration = AuxAR1(0.5, torch.full((JOINTS,), 0.1))
        learner = SuperMimicLearner(
            env,
            config,
            tmp_path / name,
            seed=SEED,
            device="cuda",
            actor=actor,
            exploration=exploration,
        )
        reports = _Reports()
        torch.manual_seed(SEED)
        assert learner.train(run=run, sink=reports)["completed"]
        trained.append((learner, reports))
    (eager, eager_reports), (graph, graph_reports) = trained
    assert graph._collect_act_graph.replaying and graph._collect_post_graph.replaying
    if issubclass(make_env, ArmObjectEnv):
        # The arm publishes its episode statistics late: the post-step graph was
        # re-recorded with them, and it still replays.
        assert {"ep_len", "ep_ret_norm"} <= set(graph._post_step_keys)
        assert set(graph._collect_post_graph.inputs) == set(graph._post_step_keys)
    _assert_same_training(eager, graph)
    # The period's statistics agree too: the arm's episode length (from the fields that
    # arrived late and re-recorded the graph) and the retarget task's exam survival.
    reference, report = eager_reports.reports[-1].period, graph_reports.reports[-1].period
    assert reference.collect_means == pytest.approx(report.collect_means, rel=1e-5, abs=1e-5)


def test_state_rollout_takes_the_imagined_steps_without_their_gradient() -> None:
    initial = torch.zeros(2, 3)
    imagined = [torch.full((2, 3), float(index), requires_grad=True) for index in range(4)]
    rollout = state_rollout(initial, imagined)
    assert rollout.shape == (10, 3) and not rollout.requires_grad
    # Time-major: the initial state, then the imagined steps, each over the batch.
    torch.testing.assert_close(
        rollout[:, 0], torch.tensor([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
    )


def test_the_step_aware_aux_reads_the_imagined_landing_state(tmp_path) -> None:
    env = RetargetEnv()
    learner = SuperMimicLearner(env, make_config(), tmp_path, seed=SEED)
    mdp = env.supermimic_mdp
    learner.collect(4)  # the world model's output statistics are no longer zero
    state, obs_hist = torch.randn(5, DIM), torch.randn(5, 1, DIM)
    with torch.no_grad():
        next_state, action, _, next_aux, _ = learner._imag_step(
            state, obs_hist, None, None, {"phase": torch.zeros(5)}, None, None
        )
    landing, taken = mdp.last_step
    # The step the auxiliary tensors advanced on is the world model's landing state
    # for the action the actor took, not the start.
    torch.testing.assert_close(taken, action, rtol=0, atol=0)
    with torch.no_grad():
        torch.testing.assert_close(landing, learner.wm.step(state, taken, None), rtol=0, atol=0)
    assert not torch.equal(landing, state)
    torch.testing.assert_close(next_state, landing, rtol=0, atol=0)


def test_the_step_aware_aux_reads_the_exam_rows_landing_state(tmp_path) -> None:
    env = RetargetEnv()
    learner = SuperMimicLearner(env, make_exam_config(), tmp_path, seed=SEED)
    assert learner.train(run=make_run(iterations=2, log_every=1, checkpoint_every=1000))[
        "completed"
    ]
    assert learner._exam_rows == 4
    learner.collect(1)
    landing, taken = env.supermimic_mdp.last_step
    transition = env.state.info[TRANSITION_KEY]
    # The exam worlds' landing state is the environment's own ``s1`` of those rows.
    torch.testing.assert_close(landing, transition["s1"][-4:], rtol=0, atol=0)
    torch.testing.assert_close(taken, transition["a"][-4:], rtol=0, atol=0)


# --- The optional fields, each on its own ------------------------------------------------------


class ClockOnStateOnly(ArmObjectEnv):
    """The arm task with its episode clock on the state record only."""

    def _record(self, state, previous_action) -> dict:
        record = super()._record(state, previous_action)
        record["ep_step"] = self.steps.clone()
        return record


class TermOnly(FakeEnv):
    """FakeEnv publishing hard terminations (every end is one) but no episode statistics."""

    def step(self, actions):
        state = super().step(actions)
        transition = state.info[TRANSITION_KEY]
        for key in ("ep_len", "ep_ret_norm"):
            transition.pop(key, None)
        transition["term"] = transition["done"]
        return state


class LengthOnly(FakeEnv):
    """FakeEnv publishing the episode length but no normalized return."""

    def step(self, actions):
        state = super().step(actions)
        state.info[TRANSITION_KEY].pop("ep_ret_norm", None)
        return state


def test_the_episode_clock_may_live_on_the_state_record_alone(tmp_path) -> None:
    env = ClockOnStateOnly()
    mdp = env.supermimic_mdp
    actor = SmallActor(mdp.obs_dim, mdp.history_length, JOINTS)
    learner = SuperMimicLearner(env, make_config(pi_opt="adam"), tmp_path, seed=SEED, actor=actor)
    assert learner._ep_step is None  # the environment's clock, not a count of the learner's
    learner.collect(ARM_EPISODE)
    torch.testing.assert_close(
        learner.buffer.data["ep_step"][:ARM_EPISODE].T.float(),
        torch.arange(ARM_EPISODE, dtype=torch.float32).expand(env.num_envs, -1),
    )


@pytest.mark.parametrize("stats_on_device", [False, True])
@pytest.mark.parametrize(
    ("env_type", "lists", "period"),
    [
        (
            TermOnly,
            {"ep_len": [], "ep_ret": [], "term": [0.0, 0.0, 2.0], "done": [0.0, 0.0, 2.0]},
            (0.0, 0.0, 1.0),
        ),
        (
            LengthOnly,
            {"ep_len": [3.0], "ep_ret": [], "term": [0.0, 0.0, 0.0], "done": [0.0, 0.0, 2.0]},
            (3.0, 0.0, 0.0),
        ),
    ],
    ids=["term_only", "length_only"],
)
def test_episode_statistics_fields_are_optional_one_by_one(
    tmp_path, env_type, lists, period, stats_on_device
) -> None:
    learner = SuperMimicLearner(
        env_type(), make_config(stats_on_device=stats_on_device), tmp_path, seed=SEED
    )
    learner.collect(3)  # one episode of FakeEnv: three steps, the last ends it
    if stats_on_device:
        stats = learner._read_dev_stats()
        assert (stats["ep_len"], stats["ep_ret_norm"], stats["term_frac"]) == pytest.approx(period)
    else:
        assert {key: learner.stats[key] for key in lists} == lists
