"""Actor factory used by the downstream training entrypoint."""

from __future__ import annotations

from unisupermimic.models.visual import DepthEncoder, MultiEncoderAE, VisualTaskSpec, build_mlp


def build_visual_actor(
    *,
    obs_dim: int = 93,
    action_dim: int = 29,
    history_length: int = 10,
    image_shape: tuple[int, int] = (58, 87),
    command_dim: int = 15,
    motion_goal_dim: int = 670,
    latent_dim: int = 32,
    hidden_dims: tuple[int, ...] = (2048, 1024, 512, 256),
    feature_dim: int = 128,
    latent_bc_weight: float = 0.1,
    no_sync: bool = False,
) -> MultiEncoderAE:
    """Build the motion-anchor/vision actor with the reference shared decoder."""
    vision_goal_dim = image_shape[0] * image_shape[1] + command_dim

    def build_motion_encoder(_obs: int, _history: int, hidden: tuple[int, ...], latent: int):
        return build_mlp(motion_goal_dim, hidden, latent)

    def build_vision_encoder(obs: int, history: int, hidden: tuple[int, ...], latent: int):
        return DepthEncoder(image_shape, command_dim, obs, history, hidden, latent, feature_dim)

    return MultiEncoderAE(
        obs_dim,
        action_dim,
        [
            VisualTaskSpec("motion", motion_goal_dim, build_motion_encoder, normalize_goal=True),
            VisualTaskSpec(
                "vision",
                vision_goal_dim,
                build_vision_encoder,
                normalize_goal=False,
                goal_is_nondifferentiable=True,
            ),
        ],
        {"motion": 0.5, "vision": 0.5},
        latent_dim=latent_dim,
        hidden_dims=hidden_dims,
        latent_bc_weight=latent_bc_weight,
        history_length=history_length,
        no_sync=no_sync,
    )


__all__ = ["build_visual_actor"]
