"""The task contract: record schemas, fail-closed validation and the MDP defaults."""

from __future__ import annotations

import pytest
import torch

from tests.fakes import FakeEnv, FakeMdp, make_config
from unisupermimic import SuperMimicLearner, TensorSpec
from unisupermimic.contracts import (
    MdpBase,
    aux_specs,
    frame_fields,
    get_supermimic_mdp,
    replay_schema,
    state_record_schema,
    transition_record_schema,
    validate_record,
)


class _Codec:
    state_dim = 4
    action_dim = 2


class BareMdp(MdpBase):
    """A task without goal, previous action or auxiliary tensors."""

    context_dim = 1
    obs_dim = 3
    max_step_reward = 1.0
    history_length = 1

    def __init__(self) -> None:
        self.codec = _Codec()


def test_frame_task_schemas_carry_previous_action_and_aux() -> None:
    mdp = FakeMdp()
    # The episode clock is not a task field: the learner keeps it (or reads the
    # environment's), and the replay buffer always stores it.
    assert state_record_schema(mdp) == {
        "s": TensorSpec((17,), torch.float32),
        "xi": TensorSpec((2,), torch.float32),
        "a_prev": TensorSpec((2,), torch.float32),
        "f": TensorSpec((), torch.int64),
    }
    assert transition_record_schema(mdp) == {
        "s": TensorSpec((17,), torch.float32),
        "s1": TensorSpec((17,), torch.float32),
        "a": TensorSpec((2,), torch.float32),
        "a_prev": TensorSpec((2,), torch.float32),
        "xi": TensorSpec((2,), torch.float32),
        "r": TensorSpec((), torch.float32),
        "f": TensorSpec((), torch.int64),
        "done": TensorSpec((), torch.bool),
    }
    replay = replay_schema(mdp)
    assert list(replay) == [
        "s",
        "s1",
        "a",
        "a_prev",
        "xi",
        "r",
        "f",
        "ep_step",
        "done",
        "truncated",
    ]
    assert replay["ep_step"] == TensorSpec((), torch.int32)  # the buffer stores int32
    assert frame_fields(replay) == ("s", "a_prev", "xi", "f")
    assert aux_specs(mdp) == {"f": TensorSpec((), torch.int64)}


def test_bare_task_schemas_drop_previous_action_and_aux() -> None:
    mdp = BareMdp()
    assert list(state_record_schema(mdp)) == ["s", "xi"]
    assert list(transition_record_schema(mdp)) == ["s", "s1", "a", "xi", "r", "done"]
    assert state_record_schema(mdp)["s"] == TensorSpec((4,), torch.float32)
    assert transition_record_schema(mdp)["a"] == TensorSpec((2,), torch.float32)


def test_validate_record_accepts_the_published_layout_and_integer_widths() -> None:
    schema = transition_record_schema(FakeMdp())
    record = {
        "s": torch.zeros(3, 17),
        "s1": torch.zeros(3, 17),
        "a": torch.zeros(3, 2),
        "a_prev": torch.zeros(3, 2),
        "xi": torch.zeros(3, 2),
        "r": torch.zeros(3),
        "f": torch.zeros(3, dtype=torch.int64),
        "ep_step": torch.zeros(3, dtype=torch.int32),  # int32 or int64: either arrives
        "done": torch.zeros(3, dtype=torch.bool),
        "term": torch.zeros(3, dtype=torch.bool),  # logging-only extras are fine
        "ep_len": torch.zeros(3),
    }
    validate_record(record, schema, "record")
    record["f"] = record["f"].to(torch.int32)
    validate_record(record, schema, "record")


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda record: record.pop("f"), r"missing \['f'\]$"),
        (lambda record: record.update(s=torch.zeros(3, 16)), r"record\['s'\] must have shape"),
        (lambda record: record.update(r=torch.zeros(3, 1)), r"record\['r'\] must have shape"),
        (lambda record: record.update(done=torch.zeros(3)), r"record\['done'\] must have dtype"),
        (
            lambda record: record.update(s=torch.zeros(3, 17, dtype=torch.float64)),
            "must have dtype",
        ),
        (lambda record: record.update(a=[0.0] * 3), r"record\['a'\] must be a tensor"),
        (lambda record: record.update(f=torch.zeros(3)), r"record\['f'\] must have dtype"),
    ],
)
def test_validate_record_fails_closed(mutate, message) -> None:
    schema = transition_record_schema(FakeMdp())
    record = {
        "s": torch.zeros(3, 17),
        "s1": torch.zeros(3, 17),
        "a": torch.zeros(3, 2),
        "a_prev": torch.zeros(3, 2),
        "xi": torch.zeros(3, 2),
        "r": torch.zeros(3),
        "f": torch.zeros(3, dtype=torch.int64),
        "ep_step": torch.zeros(3, dtype=torch.int64),
        "done": torch.zeros(3, dtype=torch.bool),
    }
    mutate(record)
    with pytest.raises((ValueError, TypeError), match=message):
        validate_record(record, schema, "record")


def test_validate_record_leaves_unknown_keys_alone_and_soft_checks_the_clock() -> None:
    schema = transition_record_schema(FakeMdp())
    record = {
        "s": torch.zeros(3, 17),
        "s1": torch.zeros(3, 17),
        "a": torch.zeros(3, 2),
        "a_prev": torch.zeros(3, 2),
        "xi": torch.zeros(3, 2),
        "r": torch.zeros(3),
        "f": torch.zeros(3, dtype=torch.int64),
        "done": torch.zeros(3, dtype=torch.bool),
        # Whatever else the environment publishes is passed through unchecked.
        "extra": torch.zeros(3, 7),
        "nested": {"anything": "here"},
        "ep_len": torch.zeros(3),
    }
    validate_record(record, schema, "record")
    # An episode clock, when present, must be an integer scalar per environment.
    record["ep_step"] = torch.zeros(3, dtype=torch.int32)
    validate_record(record, schema, "record")
    record["ep_step"] = torch.zeros(3)
    with pytest.raises(ValueError, match=r"record\['ep_step'\] must have dtype"):
        validate_record(record, schema, "record")
    record["ep_step"] = torch.zeros(3, 1, dtype=torch.int64)
    with pytest.raises(ValueError, match=r"record\['ep_step'\] must have shape"):
        validate_record(record, schema, "record")


def test_auxiliary_tensors_may_not_shadow_record_fields() -> None:
    class Clashing(MdpBase):
        context_dim = 0

        def __init__(self, name: str) -> None:
            self.codec = _Codec()
            self.name = name

        @property
        def aux_schema(self):
            return {self.name: TensorSpec((), torch.float32)}

        def reward(self, state, aux, action, previous_action):
            del state, aux, action, previous_action
            return torch.zeros(1)

    for name in ("r", "done", "s1", "xi", "ep_step", "term"):
        with pytest.raises(ValueError, match="must not shadow record fields"):
            aux_specs(Clashing(name))
    assert list(aux_specs(Clashing("f"))) == ["f"]


def test_get_supermimic_mdp_fails_closed() -> None:
    env = FakeEnv()
    assert get_supermimic_mdp(env) is env.mdp
    with pytest.raises(TypeError, match="does not provide the SuperMimic MDP contract"):
        get_supermimic_mdp(object())

    class NoMdp(FakeEnv):
        @property
        def supermimic_mdp(self):
            raise AttributeError("no MDP here")

    with pytest.raises(TypeError, match="does not provide the SuperMimic MDP contract"):
        get_supermimic_mdp(NoMdp())


def test_mdp_base_defaults_are_no_goal_no_aux_and_all_starts_valid() -> None:
    mdp = BareMdp()
    assert mdp.uses_previous_action is False and mdp.goal_dim == 0
    assert mdp.aux_schema == {} and mdp.advance_aux({"f": torch.zeros(3)}) == {}
    assert mdp.goal((torch.zeros(3, 4),), {}) is None
    valid = mdp.valid_imagination_start((torch.zeros(3, 4),), {}, 5)
    assert valid.tolist() == [True, True, True]
    assert valid.dtype == torch.bool


def test_learner_rejects_a_mis_sized_transition(tmp_path) -> None:
    class WrongWidth(FakeEnv):
        def step(self, actions):
            state = super().step(actions)
            state.info["supermimic"]["s1"] = state.info["supermimic"]["s1"][:, :16]
            return state

    learner = SuperMimicLearner(WrongWidth(), make_config(), tmp_path)
    with pytest.raises(ValueError, match=r"step\(\).info\['supermimic'\]\['s1'\] must have shape"):
        learner.collect(1)
