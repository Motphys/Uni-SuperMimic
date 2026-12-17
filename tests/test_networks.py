"""Numerical tests for the SuperMimic networks."""

from __future__ import annotations

import warnings

import pytest
import torch
import torch.nn.functional as F

from unisupermimic import Critic, JointTokenPolicy, Policy, RunningNorm, WorldModel, mlp, run_mlp
from unisupermimic.contracts.codec import FloatingBaseCodec, FloatingBaseState
from unisupermimic.contracts.geometry import matmul, matvec
from unisupermimic.models import networks


def test_fused_small_matrix_operations_match_torch() -> None:
    first = torch.randn(2, 4, 3, 3, requires_grad=True)
    second = torch.randn(2, 4, 3, 3, requires_grad=True)
    vector = torch.randn(2, 4, 3, requires_grad=True)

    actual_matrix = matmul(first, second)
    actual_vector = matvec(first, vector)
    expected_matrix = first @ second
    expected_vector = (first @ vector.unsqueeze(-1)).squeeze(-1)

    torch.testing.assert_close(actual_matrix, expected_matrix)
    torch.testing.assert_close(actual_vector, expected_vector)
    actual_gradients = torch.autograd.grad(
        (actual_matrix.sum() + actual_vector.sum()), (first, second, vector)
    )
    expected_gradients = torch.autograd.grad(
        (expected_matrix.sum() + expected_vector.sum()), (first, second, vector)
    )
    for actual, expected in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual, expected)


def state(batch_size: int, num_joints: int) -> FloatingBaseState:
    rotation = torch.eye(3).expand(batch_size, 3, 3).clone()
    return (
        torch.randn(batch_size, 3),
        rotation,
        torch.randn(batch_size, 3),
        torch.randn(batch_size, 3),
        torch.randn(batch_size, num_joints),
        torch.randn(batch_size, num_joints),
    )


def test_running_norm_tracks_feature_statistics() -> None:
    norm = RunningNorm(2)
    values = torch.tensor([[[1.0, 2.0], [3.0, 6.0]]])

    norm.update(values)
    normalized = norm(values)

    torch.testing.assert_close(norm.mean, torch.tensor([2.0, 4.0]))
    torch.testing.assert_close(norm.var, torch.tensor([1.0, 4.0]))
    assert norm.count.item() == 2
    assert normalized.shape == values.shape
    assert normalized.dtype == torch.float32


def test_running_norm_no_sync_matches_host_path() -> None:
    host = RunningNorm(2, max_count=5, no_sync=False)
    syncless = RunningNorm(2, max_count=5, no_sync=True)
    torch.manual_seed(0)
    values = [torch.randn(3, 2) for _ in range(4)]

    for value in values:
        host.update(value)
        syncless.update(value)

    # Freeze kicks in once ``max_count`` is crossed (3 -> 6), so the fourth update is a no-op.
    assert host.count.item() == 6
    torch.testing.assert_close(syncless.mean, host.mean)
    torch.testing.assert_close(syncless.var, host.var)
    torch.testing.assert_close(syncless.count, host.count)
    # The switch is per instance: one normalizer never changes another.
    assert RunningNorm(2).no_sync is False


def test_world_model_zero_init_step_is_identity() -> None:
    num_joints = 3
    context_dim = 4
    model = WorldModel(FloatingBaseCodec(num_joints), context_dim, hidden=(16, 16))
    current = state(5, num_joints)
    action = torch.randn(5, num_joints)
    context = torch.randn(5, context_dim)

    inputs = model.inputs(current, action, context)
    targets = model.codec.targets(current, current)
    next_state = model.step(current, action, context)
    error = model.codec.error(next_state, current)

    assert inputs.shape == (5, 13 + 3 * num_joints + context_dim)
    assert targets.shape == (5, 12 + 2 * num_joints)
    assert error.shape == targets.shape
    assert inputs.dtype == targets.dtype == error.dtype == torch.float32
    for actual, expected in zip(next_state, current, strict=True):
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(error, torch.zeros_like(error), rtol=0, atol=0)


def test_world_model_can_leave_preprocessed_task_features_unnormalized() -> None:
    codec = FloatingBaseCodec(2)

    def features(current, action, context, aux):
        return torch.cat((codec.features(current), action, context, aux["probes"]), dim=-1)

    model = WorldModel(
        codec,
        1,
        hidden=(4,),
        feature_head=features,
        input_dim=codec.feature_dim + 3 + 2,
        normalize_state_action_only=True,
    )
    current = state(3, 2)
    action = torch.randn(3, 2)
    context = torch.randn(3, 1)
    probes = torch.full((3, 2), 7.0)
    inputs = model.inputs(current, action, context, {"probes": probes})
    model.update_input_normalizer(inputs)
    seen = []
    handle = model.net.register_forward_pre_hook(lambda _, args: seen.append(args[0]))

    model.step(current, action, context, {"probes": probes})

    handle.remove()
    assert model.in_norm.mean.shape == (codec.feature_dim + codec.action_dim,)
    torch.testing.assert_close(seen[0][:, -3:], inputs[:, -3:])
    torch.testing.assert_close(
        model.in_norm.mean, inputs[:, : codec.feature_dim + codec.action_dim].mean(0)
    )


def test_world_model_integrates_frame_local_increments() -> None:
    model = WorldModel(FloatingBaseCodec(2), 1, hidden=(4,))
    rotation = torch.tensor([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]])
    current: FloatingBaseState = (
        torch.zeros(1, 3),
        rotation,
        torch.zeros(1, 3),
        torch.zeros(1, 3),
        torch.zeros(1, 2),
        torch.zeros(1, 2),
    )
    increment = torch.zeros(16)
    increment[0:3] = torch.tensor([1.0, 2.0, 3.0])
    increment[6:9] = torch.tensor([0.1, 0.2, 0.3])
    increment[9:12] = torch.tensor([0.4, 0.5, 0.6])
    increment[12:14] = torch.tensor([0.7, 0.8])
    increment[14:16] = torch.tensor([0.9, 1.0])
    with torch.no_grad():
        model.out_norm.mean.copy_(increment)

    next_state = model.step(current, torch.zeros(1, 2), torch.zeros(1, 1))

    torch.testing.assert_close(
        next_state[0],
        (rotation @ increment[0:3].unsqueeze(-1)).squeeze(-1),
    )
    torch.testing.assert_close(next_state[1], rotation)
    torch.testing.assert_close(
        next_state[2],
        (rotation @ increment[6:9].unsqueeze(-1)).squeeze(-1),
    )
    torch.testing.assert_close(
        next_state[3],
        (rotation @ increment[9:12].unsqueeze(-1)).squeeze(-1),
    )
    torch.testing.assert_close(next_state[4], increment[12:14].unsqueeze(0))
    torch.testing.assert_close(next_state[5], increment[14:16].unsqueeze(0))


def test_world_model_checkpoint_roundtrip_keeps_normalizers() -> None:
    model = WorldModel(FloatingBaseCodec(2, structured=True), 1, hidden=(4,))
    with torch.no_grad():
        for name in ("in_norm", "out_norm", "inc_norm"):
            getattr(model, name).mean.normal_()
            getattr(model, name).var.fill_(2.0)
            getattr(model, name).count.fill_(12.0)

    restored = WorldModel(FloatingBaseCodec(2, structured=True), 1, hidden=(4,))
    restored.load_state_dict(model.state_dict())

    for name in ("in_norm", "out_norm", "inc_norm"):
        for key in ("mean", "var", "count"):
            torch.testing.assert_close(
                getattr(restored, name).state_dict()[key],
                getattr(model, name).state_dict()[key],
                rtol=0,
                atol=0,
            )


def test_policy_and_critic_shapes_and_dtypes() -> None:
    batch_size = 4
    action_dim = 3
    policy = Policy(obs_dim=5, goal_dim=7, action_dim=action_dim, hist=4, z_dim=3)
    critic = Critic(in_dim=9)

    action = policy(torch.randn(batch_size, 4, 5), torch.randn(batch_size, 7))
    value = critic(torch.randn(batch_size, 9))

    assert action.shape == (batch_size, action_dim)
    assert value.shape == (batch_size,)
    assert action.dtype == value.dtype == torch.float32
    assert torch.count_nonzero(policy.dec[-1].bias) == 0
    assert policy.muon_modules == (policy.enc, policy.dec)
    # A task without a goal gets a goal-less policy: no goal encoder, one Muon stream,
    # and the decoder reads the history alone.
    plain = Policy(obs_dim=5, goal_dim=0, action_dim=action_dim, hist=4, z_dim=3)
    plain_action = plain(torch.randn(batch_size, 4, 5), None)
    assert plain_action.shape == (batch_size, action_dim)
    assert plain.enc is None and plain.goal_norm is None
    assert plain.muon_modules == (plain.dec,)
    assert plain.dec[0].in_features == 5 * 4
    with pytest.raises(ValueError, match="goal_dim must be non-negative"):
        Policy(obs_dim=5, goal_dim=-1, action_dim=action_dim)


def test_run_mlp_autocast_follows_input_device() -> None:
    net = mlp(4, (8,), 1)
    x = torch.randn(3, 4)
    with warnings.catch_warnings():
        # CPU inputs must skip autocast silently (no "Disabling autocast").
        warnings.simplefilter("error")
        out = run_mlp(net, x, torch.bfloat16)
    assert out.dtype == torch.float32
    torch.testing.assert_close(out, net(x))


def test_run_mlp_autocasts_on_mps() -> None:
    if not torch.backends.mps.is_available():
        return
    net = mlp(4, (8,), 1).to("mps")
    x = torch.randn(3, 4, device="mps")
    out = run_mlp(net, x, torch.bfloat16)
    assert out.dtype == torch.float32
    assert out.device.type == "mps"
    torch.testing.assert_close(out.cpu(), net.cpu()(x.cpu()), rtol=2e-2, atol=2e-3)


def test_joint_policy_forward_backward_and_optimizer_split() -> None:
    policy = JointTokenPolicy(
        obs_dim=5,
        goal_dim=14,
        goal_frames=2,
        hist=4,
        num_joints=3,
        dim=8,
        heads=2,
        ff_dim=16,
    )
    obs_hist = torch.randn(4, 4, 5)
    goal = torch.randn(4, 14)

    action = policy(obs_hist, goal)
    action.square().mean().backward()

    assert action.shape == (4, 3)
    assert action.dtype == torch.float32
    assert torch.count_nonzero(policy.action.bias) == 0
    muon_parameters = policy.muon_parameters()
    assert len(muon_parameters) == 15
    assert all(parameter.grad is not None for parameter in muon_parameters)
    muon_ids = {id(parameter) for parameter in muon_parameters}
    assert id(policy.ref_stem.weight) not in muon_ids
    assert id(policy.hist_stem.weight) not in muon_ids
    assert id(policy.action.weight) not in muon_ids


def test_joint_attention_matches_sdpa_forward_and_backward() -> None:
    torch.manual_seed(5)
    attention = networks._JointAttention(dim=8, heads=2)
    reference = torch.randn(2, 3, 8)
    history = torch.randn(2, 4, 8)
    reference_position = torch.randn(1, 3, 8)
    history_position = torch.randn(1, 4, 8)

    actual = attention(reference, history, reference_position, history_position)

    ref = attention.ref_norm(reference)
    hist = attention.hist_norm(history)
    query = torch.cat(
        (attention.ref_q(ref + reference_position), attention.hist_q(hist + history_position)),
        1,
    )
    key = torch.cat(
        (attention.ref_k(ref + reference_position), attention.hist_k(hist + history_position)),
        1,
    )
    value = torch.cat((attention.ref_v(ref), attention.hist_v(hist)), 1)
    expected_attended = F.scaled_dot_product_attention(
        attention._split_heads(query),
        attention._split_heads(key),
        attention._split_heads(value),
        dropout_p=0.0,
    )
    expected_attended = expected_attended.transpose(1, 2).reshape(
        query.shape[0], query.shape[1], -1
    )
    ref_out, hist_out = expected_attended.split((reference.shape[1], history.shape[1]), dim=1)
    expected = (reference + attention.ref_out(ref_out), history + attention.hist_out(hist_out))

    for actual_value, expected_value in zip(actual, expected, strict=True):
        torch.testing.assert_close(actual_value, expected_value, rtol=1e-5, atol=1e-6)

    actual_loss = torch.stack([value.square().mean() for value in actual]).sum()
    expected_loss = torch.stack([value.square().mean() for value in expected]).sum()
    actual_loss.backward()
    actual_grads = {
        name: parameter.grad.detach().clone()
        for name, parameter in attention.named_parameters()
        if parameter.grad is not None
    }
    attention.zero_grad(set_to_none=True)
    expected_loss.backward()
    for name, parameter in attention.named_parameters():
        assert parameter.grad is not None
        torch.testing.assert_close(parameter.grad, actual_grads[name], rtol=1e-5, atol=1e-6)


def test_joint_policy_default_architecture_contract() -> None:
    policy = JointTokenPolicy(obs_dim=93, goal_dim=730)

    assert sum(parameter.numel() for parameter in policy.parameters()) == 1_664_029
    assert sum(parameter.numel() for parameter in policy.muon_parameters()) == 1_622_016
    assert policy.ref_position.shape == (1, 10, 192)
    assert policy.hist_position.shape == (1, 10, 192)
    assert not any("position" in name for name in policy.state_dict())


def test_joint_policy_rejects_incompatible_shapes() -> None:
    with pytest.raises(ValueError, match="divisible by goal_frames"):
        JointTokenPolicy(obs_dim=5, goal_dim=15, goal_frames=2)
    with pytest.raises(ValueError, match="divisible by heads"):
        JointTokenPolicy(obs_dim=5, goal_dim=14, goal_frames=2, dim=8, heads=3)
