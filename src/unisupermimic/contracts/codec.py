"""State codecs: how a task's state is flattened, featured, differenced and integrated.

The world model never touches a task's state directly. It reads a codec for
everything that depends on the state layout, so a task with another state
(float-base humanoid, fixed-base arm with an object, generic qpos/qvel) brings
its own codec and keeps the same learner. :class:`FloatingBaseCodec` is the
reference implementation for a floating-base robot with scalar joints.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Protocol, TypeVar, cast

import torch

from unisupermimic.contracts.geometry import (
    mat_to_6d,
    mat_to_quat,
    matmul,
    matvec,
    quat_to_mat,
    so3_exp,
    so3_log,
    yaw_mat,
)

State = TypeVar("State")


def _leaf(state: Any) -> Any:
    """The first tensor of a state, descending through (nested) tuples and mappings."""
    while not isinstance(state, torch.Tensor):
        if not isinstance(state, (Mapping, tuple)) or not state:
            raise _wrong_layout(state)
        state = next(iter(state.values())) if isinstance(state, Mapping) else state[0]
    return state


def state_batch_size(state: Any) -> int:
    """The leading batch dimension of a state, whatever its layout (tensor, tuple or mapping)."""
    return int(_leaf(state).shape[0])


def state_device(state: Any) -> torch.device:
    """The device of a state's tensors."""
    return _leaf(state).device


def _wrong_layout(value: Any) -> TypeError:
    """The error for a state leaf that is neither a tensor nor a non-empty container of them."""
    return TypeError(
        f"a state is a tensor or holds tensors in tuples and mappings, got "
        f"{type(value).__name__}{'' if value else ' (empty)'}"
    )


def _map_state(function: Callable[[torch.Tensor], Any], state: Any) -> Any:
    """Apply ``function`` to every tensor of a state, keeping its (nested) layout."""
    if isinstance(state, torch.Tensor):
        return function(state)
    if isinstance(state, Mapping):
        return {key: _map_state(function, value) for key, value in state.items()}
    if isinstance(state, tuple):
        return tuple(_map_state(function, item) for item in state)
    raise _wrong_layout(state)


def _map_states(function: Callable[[list[Any]], Any], states: Sequence[Any]) -> Any:
    """Apply ``function`` to the tensors at each leaf across same-shaped states."""
    first: Any = states[0]
    if isinstance(first, torch.Tensor):
        return function(list(states))
    if isinstance(first, Mapping):
        return {key: _map_states(function, [state[key] for state in states]) for key in first}
    if isinstance(first, tuple):
        return tuple(
            _map_states(function, [state[index] for state in states]) for index in range(len(first))
        )
    raise _wrong_layout(first)


def state_slice(state: State, start: int, stop: int) -> State:
    """Rows ``start:stop`` of a batched state (tensor, tuple or mapping layout)."""
    return cast(State, _map_state(lambda tensor: tensor[start:stop], state))


def state_index(state: State, indices: torch.Tensor) -> State:
    """Select batch rows by a tensor of indices."""
    return cast(State, _map_state(lambda tensor: tensor[indices], state))


def state_detach(state: State, *, requires_grad: bool = False) -> State:
    """Detach every state leaf and optionally make it a gradient-requesting leaf."""

    def detach(tensor: torch.Tensor) -> torch.Tensor:
        value = tensor.detach()
        return value.requires_grad_(True) if requires_grad and value.is_floating_point() else value

    return cast(State, _map_state(detach, state))


def state_tensors(state: Any) -> list[torch.Tensor]:
    """Return every tensor leaf in layout order."""
    leaves: list[torch.Tensor] = []

    def collect(tensor: torch.Tensor) -> torch.Tensor:
        leaves.append(tensor)
        return tensor

    _map_state(collect, state)
    return leaves


def state_leaves(state: Any) -> list[torch.Tensor]:
    """Return the floating-point leaves that require gradients, in layout order."""
    return [
        tensor
        for tensor in state_tensors(state)
        if tensor.is_floating_point() and tensor.requires_grad
    ]


def state_retain_grad(state: State) -> State:
    """Retain autograd gradients on every non-leaf floating-point state leaf."""

    def retain(tensor: torch.Tensor) -> torch.Tensor:
        if tensor.is_floating_point() and tensor.requires_grad:
            tensor.retain_grad()
        return tensor

    return cast(State, _map_state(retain, state))


def state_grad(state: State) -> State:
    """Read retained gradients, substituting zeros before a state's first contribution."""

    def grad(tensor: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(tensor) if tensor.grad is None else tensor.grad

    return cast(State, _map_state(grad, state))


def state_stack(states: Sequence[State]) -> State:
    """Stack a sequence of batched states and merge the new leading dimension into the batch."""

    def flatten(parts: list[torch.Tensor]) -> torch.Tensor:
        """Stack the parts and merge their batch dimension into the sequence dimension."""
        return torch.stack(parts).flatten(0, 1)

    return cast(State, _map_states(flatten, list(states)))


def state_stack_dim(states: Sequence[State], dim: int) -> Any:
    """Stack a sequence of batched states along a new dimension ``dim`` (tensor, tuple or mapping)."""
    return _map_states(lambda parts: torch.stack(parts, dim), list(states))


def state_rollout(initial: State, states: Sequence[State]) -> State:
    """The initial state and a detached imagined trajectory as one batch, time-major."""

    def rollout(parts: list[torch.Tensor]) -> torch.Tensor:
        """One leaf: the initial tensor, then the detached imagined steps, as one batch."""
        landed = [item.detach() for item in parts[1:]]
        return torch.cat((parts[0].unsqueeze(0), torch.stack(landed)), 0).flatten(0, 1)

    return cast(State, _map_states(rollout, [initial, *states]))


class StateCodec(Protocol[State]):
    """The state layout of a task, seen by the world model.

    All methods broadcast over leading batch dimensions, take and return
    ``float32`` tensors, and are differentiable with respect to ``state``,
    ``next_state`` and the integrated ``target``.
    """

    @property
    def state_dim(self) -> int:
        """Width of :meth:`flatten`: what the replay buffer stores per step."""
        ...

    @property
    def feature_dim(self) -> int:
        """Width of :meth:`features`: the state part of the world-model input."""
        ...

    @property
    def increment_dim(self) -> int:
        """Width of :meth:`targets`: the world-model output layout."""
        ...

    @property
    def action_dim(self) -> int:
        """Width of one action."""
        ...

    @property
    def error_floor(self) -> torch.Tensor:
        """Per-channel minimum for the increment scale in the world-model loss."""
        ...

    def flatten(self, state: State) -> torch.Tensor:
        """Serialize a batch of states into ``(batch, state_dim)``."""
        ...

    def unflatten(self, value: torch.Tensor) -> State:
        """Rebuild a batch of states from ``(batch, state_dim)``."""
        ...

    def features(self, state: State) -> torch.Tensor:
        """Return the translation- and heading-invariant features of ``state``."""
        ...

    def increments(self, state: State, next_state: State) -> torch.Tensor:
        """Return the frame-local increments from ``state`` to ``next_state``."""
        ...

    def targets(self, state: State, next_state: State) -> torch.Tensor:
        """Return what the world model regresses for the transition, in its output layout."""
        ...

    def integrate(self, state: State, target: torch.Tensor, action: torch.Tensor) -> State:
        """Apply one denormalized world-model output to ``state``."""
        ...

    def error(self, predicted: State, target: State) -> torch.Tensor:
        """Return the frame-local error of ``predicted`` against ``target`` in the target layout."""
        ...

    def to(self, device: str | torch.device) -> "StateCodec[State]":
        """Return a copy on ``device`` for a learner that runs off the environment device."""
        ...

    def spec(self) -> dict[str, Any]:
        """Return a JSON-serializable description recorded in checkpoints."""
        ...


FloatingBaseState = tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]
# (root position, root rotation matrix, root linear velocity, root angular
# velocity, joint positions, joint velocities), all ``(..., 3 | J)`` tensors.


def flatten_state(state: FloatingBaseState) -> torch.Tensor:
    """Serialize a floating-base state batch into ``(..., 13 + 2J)``."""
    position, rotation, lin_vel, ang_vel, joint_pos, joint_vel = state
    return torch.cat((position, mat_to_quat(rotation), lin_vel, ang_vel, joint_pos, joint_vel), -1)


def unflatten_state(value: torch.Tensor) -> FloatingBaseState:
    """Rebuild a floating-base state batch from ``(..., 13 + 2J)``; ``J`` follows from the width."""
    num_joints = (value.shape[-1] - 13) // 2
    joint_end = 13 + num_joints
    return (
        value[..., 0:3],
        quat_to_mat(value[..., 3:7]),
        value[..., 7:10],
        value[..., 10:13],
        value[..., 13:joint_end],
        value[..., joint_end:],
    )


def invariant_features(state: FloatingBaseState) -> torch.Tensor:
    """Return ``[height, heading-local rotation 6D, body velocities, joint state]``."""
    position, rotation, lin_vel, ang_vel, joint_pos, joint_vel = state
    heading = yaw_mat(rotation)
    rotation_t = rotation.transpose(-1, -2)
    return torch.cat(
        (
            position[..., 2:3],
            mat_to_6d(matmul(heading.transpose(-1, -2), rotation)),
            matvec(rotation_t, lin_vel),
            matvec(rotation_t, ang_vel),
            joint_pos,
            joint_vel,
        ),
        -1,
    )


class FloatingBaseCodec:
    """A floating-base robot with ``num_joints`` scalar joints.

    The state is a :data:`FloatingBaseState` in world frame, serialized as
    ``[position(3), quaternion wxyz(4), linear velocity(3), angular velocity(3),
    joint positions(J), joint velocities(J)]``. The world model sees the
    heading-invariant features and predicts frame-local increments.

    ``structured`` switches the regression target from plain increments to
    semi-implicit integration: velocities are predicted as increments, while
    positions and the root rotation are integrated from a trapezoidal velocity
    drift plus a learned residual correction. ``accel`` instead predicts only
    body and joint velocity increments and derives every pose by integration.
    ``dt`` is the control period the drift integrates over.
    """

    # Four semi-implicit substeps with a linearly changing velocity imply that the
    # new velocity contributes (n + 1) / (2n) = 0.625 of the position drift.
    DRIFT_NEW_VELOCITY_WEIGHT = 0.625

    def __init__(
        self, num_joints: int, *, structured: bool = False, accel: bool = False, dt: float = 0.02
    ):
        """Describe a floating-base robot with ``num_joints`` scalar joints.

        ``num_joints=0`` describes a free body (no actuation of its own): the
        same six-tuple with empty joint tensors, a building block for the object
        part of a task's own composite codec rather than a task codec by itself.
        """
        if isinstance(num_joints, bool) or not isinstance(num_joints, int) or num_joints < 0:
            raise ValueError(
                f"FloatingBaseCodec num_joints must be a non-negative int, got {num_joints!r}"
            )
        if dt <= 0:
            raise ValueError(f"FloatingBaseCodec dt must be positive, got {dt}")
        if structured and accel:
            raise ValueError("FloatingBaseCodec structured and accel are mutually exclusive")
        self.num_joints = num_joints
        self.structured = structured
        self.accel = accel
        self.dt = dt
        self.state_dim = 13 + 2 * num_joints
        self.feature_dim = 13 + 2 * num_joints
        self.error_dim = 12 + 2 * num_joints
        self.increment_dim = 6 + num_joints if accel else self.error_dim
        self.action_dim = num_joints
        self.error_floor = torch.cat(
            (
                torch.full((3,), 3e-3),
                torch.full((3,), 5e-3),
                torch.full((3,), 2e-2),
                torch.full((3,), 5e-2),
                torch.full((num_joints,), 3e-3),
                torch.full((num_joints,), 5e-2),
            )
        )

    def flatten(self, state: FloatingBaseState) -> torch.Tensor:
        """Serialize the state batch into ``(..., 13 + 2J)``."""
        return flatten_state(state)

    def unflatten(self, value: torch.Tensor) -> FloatingBaseState:
        """Rebuild the state batch from ``(..., 13 + 2J)``."""
        return unflatten_state(value)

    def features(self, state: FloatingBaseState) -> torch.Tensor:
        """Return the heading-invariant features of the state batch."""
        return invariant_features(state)

    @staticmethod
    def increments(state: FloatingBaseState, next_state: FloatingBaseState) -> torch.Tensor:
        """Return frame-local increments from ``state`` to ``next_state``."""
        position, rotation, lin_vel, ang_vel, joint_pos, joint_vel = state
        next_position, next_rotation, next_lin_vel, next_ang_vel, next_joint_pos, next_joint_vel = (
            next_state
        )
        heading = yaw_mat(rotation)
        rotation_t = rotation.transpose(-1, -2)
        return torch.cat(
            (
                matvec(heading.transpose(-1, -2), next_position - position),
                so3_log(matmul(rotation_t, next_rotation)),
                matvec(rotation_t, next_lin_vel - lin_vel),
                matvec(rotation_t, next_ang_vel - ang_vel),
                next_joint_pos - joint_pos,
                next_joint_vel - joint_vel,
            ),
            -1,
        )

    def _drift(
        self,
        state: FloatingBaseState,
        next_lin_vel: torch.Tensor,
        next_ang_vel: torch.Tensor,
        next_joint_vel: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the semi-implicit position drift in each increment's local frame."""
        _, rotation, lin_vel, ang_vel, _, joint_vel = state
        heading = yaw_mat(rotation)
        old_weight = self.dt * (1 - self.DRIFT_NEW_VELOCITY_WEIGHT)
        new_weight = self.dt * self.DRIFT_NEW_VELOCITY_WEIGHT
        return (
            matvec(
                heading.transpose(-1, -2),
                old_weight * lin_vel + new_weight * next_lin_vel,
            ),
            matvec(
                rotation.transpose(-1, -2),
                old_weight * ang_vel + new_weight * next_ang_vel,
            ),
            old_weight * joint_vel + new_weight * next_joint_vel,
        )

    def targets(self, state: FloatingBaseState, next_state: FloatingBaseState) -> torch.Tensor:
        """Return the regression layout: increments, with the position groups as drift residuals."""
        increment = self.increments(state, next_state)
        if self.accel:
            return torch.cat((increment[..., 6:12], increment[..., 12 + self.num_joints :]), dim=-1)
        if not self.structured:
            return increment

        d_position, d_rotation, d_lin_vel, d_ang_vel, d_joint_pos, d_joint_vel = increment.split(
            (3, 3, 3, 3, self.num_joints, self.num_joints), -1
        )
        position_drift, rotation_drift, joint_pos_drift = self._drift(
            state,
            next_state[2],
            next_state[3],
            next_state[5],
        )
        return torch.cat(
            (
                d_position - position_drift,
                d_rotation - rotation_drift,
                d_lin_vel,
                d_ang_vel,
                d_joint_pos - joint_pos_drift,
                d_joint_vel,
            ),
            -1,
        )

    def integrate(
        self, state: FloatingBaseState, target: torch.Tensor, action: torch.Tensor
    ) -> FloatingBaseState:
        """Integrate a denormalized output in the layout of :meth:`targets`; ``action`` is unused."""
        del action
        position, rotation, lin_vel, ang_vel, joint_pos, joint_vel = state
        heading = yaw_mat(rotation)
        if self.accel:
            d_lin_vel, d_ang_vel, d_joint_vel = target.split((3, 3, self.num_joints), -1)
            next_lin_vel = lin_vel + matvec(rotation, d_lin_vel)
            next_ang_vel = ang_vel + matvec(rotation, d_ang_vel)
            next_joint_vel = joint_vel + d_joint_vel
            d_position, d_rotation, d_joint_pos = self._drift(
                state, next_lin_vel, next_ang_vel, next_joint_vel
            )
            return (
                position + matvec(heading, d_position),
                matmul(rotation, so3_exp(d_rotation)),
                next_lin_vel,
                next_ang_vel,
                joint_pos + d_joint_pos,
                next_joint_vel,
            )
        d_position, d_rotation, d_lin_vel, d_ang_vel, d_joint_pos, d_joint_vel = target.split(
            (3, 3, 3, 3, self.num_joints, self.num_joints), -1
        )
        next_lin_vel = lin_vel + matvec(rotation, d_lin_vel)
        next_ang_vel = ang_vel + matvec(rotation, d_ang_vel)
        next_joint_vel = joint_vel + d_joint_vel
        if self.structured:
            position_drift, rotation_drift, joint_pos_drift = self._drift(
                state, next_lin_vel, next_ang_vel, next_joint_vel
            )
            d_position = d_position + position_drift
            d_rotation = d_rotation + rotation_drift
            d_joint_pos = d_joint_pos + joint_pos_drift

        next_position = position + matvec(heading, d_position)
        next_rotation = matmul(rotation, so3_exp(d_rotation))
        return (
            next_position,
            next_rotation,
            next_lin_vel,
            next_ang_vel,
            joint_pos + d_joint_pos,
            next_joint_vel,
        )

    @staticmethod
    def error(predicted: FloatingBaseState, target: FloatingBaseState) -> torch.Tensor:
        """Return frame-local errors in the same layout as :meth:`targets`."""
        position, rotation, lin_vel, ang_vel, joint_pos, joint_vel = target
        (
            predicted_position,
            predicted_rotation,
            predicted_lin_vel,
            predicted_ang_vel,
            predicted_joint_pos,
            predicted_joint_vel,
        ) = predicted
        heading = yaw_mat(rotation)
        rotation_t = rotation.transpose(-1, -2)
        return torch.cat(
            (
                matvec(heading.transpose(-1, -2), predicted_position - position),
                so3_log(matmul(rotation_t, predicted_rotation)),
                matvec(rotation_t, predicted_lin_vel - lin_vel),
                matvec(rotation_t, predicted_ang_vel - ang_vel),
                predicted_joint_pos - joint_pos,
                predicted_joint_vel - joint_vel,
            ),
            -1,
        )

    def to(self, device: str | torch.device) -> FloatingBaseCodec:
        """Return a copy on ``device``; the original instance is left untouched."""
        device = torch.device(device)
        if device == self.error_floor.device:
            return self
        new = copy.copy(self)
        new.error_floor = self.error_floor.to(device)
        return new

    def spec(self) -> dict[str, Any]:
        """Return the joint count, codec mode and control period."""
        return {
            "type": "floating_base",
            "num_joints": self.num_joints,
            "structured": self.structured,
            "accel": self.accel,
            "dt": self.dt,
        }


__all__ = [
    "FloatingBaseCodec",
    "FloatingBaseState",
    "StateCodec",
    "flatten_state",
    "invariant_features",
    "state_batch_size",
    "state_detach",
    "state_device",
    "state_grad",
    "state_index",
    "state_leaves",
    "state_retain_grad",
    "state_rollout",
    "state_slice",
    "state_stack",
    "state_stack_dim",
    "state_tensors",
    "unflatten_state",
]
