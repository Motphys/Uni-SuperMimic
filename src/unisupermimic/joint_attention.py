"""Opt-in configuration for the Joint Attention policy."""

from dataclasses import dataclass
from typing import Literal

from unisupermimic.config import SuperMimicConfig


@dataclass(frozen=True)
class JointAttentionConfig(SuperMimicConfig):
    """Learner settings for a Joint Attention actor and its resumable checkpoints."""

    policy_type: Literal["joint"] = "joint"
    joint_dim: int = 192
    joint_heads: int = 4
    joint_ff_dim: int = 512
    checkpoint_replay: bool = False

    def __post_init__(self) -> None:
        """Validate the token dimensions and attention head layout."""
        super().__post_init__()
        if self.policy_type != "joint":
            raise ValueError("JointAttentionConfig requires policy_type='joint'")
        for name in ("joint_dim", "joint_heads", "joint_ff_dim"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        if self.joint_dim % self.joint_heads:
            raise ValueError("joint_dim must be divisible by joint_heads")

    @classmethod
    def shape_fields(cls) -> tuple[str, ...]:
        """Include the actor layout in the policy compatibility check."""
        return (*super().shape_fields(), "policy_type", "joint_dim", "joint_heads", "joint_ff_dim")
