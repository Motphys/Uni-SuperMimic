"""A minimal SuperMimic task for the learner tests.

A floating-base body with two joints whose "motion" is a frame index: every
head is a cheap closed form, so the tests exercise the learner's machinery,
not a simulator.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import torch

from unisupermimic import (
    FloatingBaseCodec,
    RunConfig,
    SuperMimicConfig,
    SuperMimicLearner,
    TensorSpec,
)
from unisupermimic.contracts import MdpBase

STATE_KEY = "supermimic_state"
TRANSITION_KEY = "supermimic"

GOAL_FRAME_DIM, GOAL_FRAMES, HISTORY = 3, 2, 2
SEED = 0


def make_config(**overrides) -> SuperMimicConfig:
    """A small, fast, CPU-friendly learner configuration (fp32, eager, Muon)."""
    values = dict(
        buffer_steps=16,
        utd=1.0,
        horizon=2,
        wm_hidden=(8, 8),
        policy_hidden=(8, 8),
        critic_hidden=(8, 8),
        wm_window=2,
        wm_batches=1,
        wm_batch=4,
        pi_batch=4,
        lr=1e-3,
        critic_epochs=1,
        critic_minibatches=2,
        amp="none",
        compile=False,
    )
    values.update(overrides)
    return SuperMimicConfig(**values)


def make_run(**overrides) -> RunConfig:
    """The run controls of ``make_config``'s learner: one iteration, one log row, one checkpoint."""
    values = dict(iterations=1, log_every=1, checkpoint_every=1)
    values.update(overrides)
    return RunConfig(**values)


def make_learner(env, config, log_dir, *, seed: int = SEED, **kwargs) -> SuperMimicLearner:
    """A seeded learner: two of them start from the same network init."""
    return SuperMimicLearner(env, config, log_dir, seed=seed, **kwargs)


def eager_config(**overrides) -> SuperMimicConfig:
    """``make_config()`` with every launch-overhead switch forced onto its original path.

    The switches default to ``auto`` (on for a CUDA device), so a test that isolates one
    of them pins the others to eager / synced whichever device it runs on.
    """
    values = dict(
        critic_update="eager",
        wm_graph=False,
        policy_graph=False,
        optimizer_graph=False,
        collect_graph=False,
        stats_on_device=False,
    )
    values.update(overrides)
    return replace(make_config(), **values)


class FakeMdp(MdpBase):
    """Frame-indexed heads over the two-joint floating-base codec."""

    uses_previous_action = True
    context_dim = 2
    obs_dim = 6
    goal_frame_dim = GOAL_FRAME_DIM
    goal_frames = GOAL_FRAMES
    goal_dim = GOAL_FRAME_DIM * GOAL_FRAMES
    max_step_reward = 0.1
    history_length = HISTORY

    def __init__(self, num_joints: int = 2) -> None:
        self.codec = FloatingBaseCodec(num_joints)

    @property
    def aux_schema(self) -> dict[str, TensorSpec]:
        return {"f": TensorSpec((), torch.int64)}

    def advance_aux(self, aux: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {"f": aux["f"] + 1}

    def observe(
        self,
        state,
        previous_action: torch.Tensor | None,
        context: torch.Tensor,
        aux: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        assert previous_action is not None
        return torch.cat(
            (state[0][..., :1], previous_action, context, aux["f"].float().unsqueeze(-1)), -1
        )

    def add_noise(self, obs: torch.Tensor) -> torch.Tensor:
        return obs

    def goal(self, state, aux: dict[str, torch.Tensor]) -> torch.Tensor:
        del state
        return aux["f"].float().unsqueeze(-1).expand(-1, self.goal_dim)

    def reward(
        self,
        state,
        aux: dict[str, torch.Tensor],
        action: torch.Tensor,
        previous_action: torch.Tensor | None,
    ) -> torch.Tensor:
        assert previous_action is not None
        del aux
        tracking = self.max_step_reward * torch.exp(-(state[0] - 0.1).square().mean(-1))
        return tracking - 0.001 * (action - previous_action).square().mean(-1)

    def soft_termination(self, state, aux: dict[str, torch.Tensor]) -> torch.Tensor:
        del state
        return torch.zeros_like(aux["f"], dtype=torch.float32)

    def critic_features(
        self, state, aux: dict[str, torch.Tensor], normalized_context: torch.Tensor
    ) -> torch.Tensor:
        return torch.cat(
            (state[0], state[4], normalized_context, aux["f"].float().unsqueeze(-1)), -1
        )

    def normalize_context(self, context: torch.Tensor) -> torch.Tensor:
        return torch.tanh(context)

    def valid_imagination_start(
        self, state, aux: dict[str, torch.Tensor], horizon: int
    ) -> torch.Tensor:
        del state, horizon
        return torch.ones_like(aux["f"], dtype=torch.bool)

    def to(self, device: str | torch.device) -> FakeMdp:
        self.moved_to = torch.device(device)
        return self


class LinearActor(torch.nn.Module):
    """A task's own actor with the bare contract: one Linear layer, no normalizers."""

    def __init__(self, in_features: int = 12, action_dim: int = 2) -> None:
        super().__init__()
        self.net = torch.nn.Linear(in_features, action_dim)

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor | None) -> torch.Tensor:
        del goal  # a goal-less actor ignores the goal it is handed
        return self.net(obs_hist.flatten(-2))


@dataclass
class FakeState:
    obs: dict[str, torch.Tensor]
    reward: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    info: dict
    final_observation: None = None


class FakeEnv:
    """Deterministic short episodes (three steps) with resets onto the initial state."""

    def __init__(self, num_envs: int = 2, device: str | torch.device = "cpu"):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.mdp = FakeMdp()
        self.state: FakeState | None = None
        joints = self.mdp.codec.action_dim
        self.initial_state = torch.zeros(num_envs, 13 + 2 * joints, device=device)
        self.initial_state[:, 3] = 1.0
        self.initial_frames = torch.arange(num_envs, dtype=torch.long, device=device)
        self.context = torch.full((num_envs, self.mdp.context_dim), 0.2, device=device)

    @property
    def supermimic_mdp(self) -> FakeMdp:
        return self.mdp

    def init_state(self) -> FakeState:
        info = {
            "s": self.initial_state.clone(),
            "f": self.initial_frames.clone(),
            "xi": self.context.clone(),
            "a_prev": torch.zeros(self.num_envs, self.mdp.codec.action_dim, device=self.device),
            "ep_step": torch.zeros(self.num_envs, dtype=torch.int32, device=self.device),
        }
        self.state = FakeState(
            obs={},
            reward=torch.zeros(self.num_envs, device=self.device),
            terminated=torch.zeros(self.num_envs, dtype=torch.bool, device=self.device),
            truncated=torch.zeros(self.num_envs, dtype=torch.bool, device=self.device),
            info={STATE_KEY: info},
        )
        return self.state

    def step(self, actions: torch.Tensor) -> FakeState:
        assert self.state is not None
        current = self.state.info[STATE_KEY]
        next_state = current["s"].clone()
        next_state[:, :3] += 0.001
        joints = self.mdp.codec.action_dim
        next_state[:, 13 : 13 + joints] += 0.01 * actions
        next_state[:, 13 + joints :] += 0.001 * actions
        next_frames = current["f"] + 1
        episode_steps = current["ep_step"] + 1
        done = episode_steps >= 3
        reward = self.mdp.reward(
            (
                next_state[:, 0:3],
                torch.eye(3).expand(self.num_envs, 3, 3),
                next_state[:, 7:10],
                next_state[:, 10:13],
                next_state[:, 13 : 13 + joints],
                next_state[:, 13 + joints :],
            ),
            {"f": next_frames},
            actions,
            current["a_prev"],
        )
        transition = {
            "s": current["s"].clone(),
            "s1": next_state.clone(),
            "a": actions.clone(),
            "a_prev": current["a_prev"].clone(),
            "xi": current["xi"].clone(),
            "r": reward,
            "f": current["f"].clone(),
            "ep_step": current["ep_step"].clone(),
            "done": done,
            "term": torch.zeros_like(done),
        }
        if bool(done.any()):
            transition["ep_len"] = episode_steps[done].float()
            transition["ep_ret_norm"] = reward[done] / (
                episode_steps[done].float() * self.mdp.max_step_reward
            )
        post_reset_state = next_state.clone()
        post_reset_state[done] = self.initial_state[done]
        post_reset_action = torch.where(done.unsqueeze(-1), torch.zeros_like(actions), actions)
        post_reset_steps = torch.where(done, torch.zeros_like(episode_steps), episode_steps)
        info = {
            "s": post_reset_state,
            "f": next_frames,
            "xi": current["xi"].clone(),
            "a_prev": post_reset_action,
            "ep_step": post_reset_steps,
        }
        self.state = FakeState(
            obs={},
            reward=reward,
            terminated=done,
            truncated=torch.zeros_like(done),
            info={STATE_KEY: info, TRANSITION_KEY: transition},
        )
        return self.state


class ExamFakeEnv(FakeEnv):
    """FakeEnv with the exam activation hook the learner drives."""

    def __init__(self, num_envs: int = 8, device: str | torch.device = "cpu"):
        super().__init__(num_envs, device)
        self.exam_activations: list[int] = []

    def enable_supermimic_exams(self, num_rows: int) -> None:
        assert self.state is not None
        self.exam_activations.append(num_rows)
        # Value-only activation: the last rows restart on a clip first frame
        # (frame 0 here) with a fresh episode.
        current = self.state.info[STATE_KEY]
        current["f"][self.num_envs - num_rows :] = 0
        current["ep_step"][self.num_envs - num_rows :] = 0


class MarginFakeEnv(ExamFakeEnv):
    """ExamFakeEnv with the exams-v2 margin hooks the learner drives."""

    def __init__(self, num_envs: int = 8, device: str | torch.device = "cpu"):
        super().__init__(num_envs, device)
        self.margin_config: tuple[float, float] | None = None
        self.exam_refreshes: list[int] = []

    def configure_supermimic_exam_margin(self, *, frontier_frac: float, fail_ema: float) -> None:
        self.margin_config = (frontier_frac, fail_ema)

    def refresh_supermimic_exam_clips(self, num_rows: int) -> torch.Tensor:
        self.exam_refreshes.append(num_rows)
        return torch.tensor(0.42)


def make_exam_config(**overrides) -> SuperMimicConfig:
    """Exams on half of eight worlds from iteration 1, with the EMA policy they need."""
    values = dict(
        pi_ema=0.995,
        exam_start_iter=1,
        exam_frac=0.5,
        exam_share_ramp=0.9,
        exam_ramp_iters=4,
    )
    values.update(overrides)
    return replace(make_config(), **values)


__all__ = [
    "ExamFakeEnv",
    "LinearActor",
    "FakeEnv",
    "FakeMdp",
    "FakeState",
    "MarginFakeEnv",
    "STATE_KEY",
    "TRANSITION_KEY",
    "eager_config",
    "make_config",
    "make_learner",
    "make_exam_config",
    "make_run",
]
