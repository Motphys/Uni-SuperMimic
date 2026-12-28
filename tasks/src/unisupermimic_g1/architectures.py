"""Named policy architectures and their shared training, evaluation and snapshot contracts."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, cast

from omegaconf import DictConfig, OmegaConf

from unisupermimic import (
    CHECKPOINT_FORMAT,
    ActorFactory,
    JointTokenPolicy,
    Policy,
    SuperMimicConfig,
)
from unisupermimic.contracts import SuperMimicActor, SuperMimicMdp


@dataclass(frozen=True)
class PolicyArchitecture:
    """One named architecture's spec fields, constructor and legacy checkpoint decoder."""

    version: int
    algo_fields: Mapping[str, str]
    build: Callable[[SuperMimicMdp, SuperMimicConfig, Mapping[str, Any]], SuperMimicActor]
    legacy_config: Callable[[Mapping[str, Any], bool], dict[str, Any]] | None = None

    def config_from_algo(self, algo: Any) -> dict[str, Any]:
        """Extract this architecture's resolved JSON config from the application's algo node."""
        config = {}
        defaults = SuperMimicConfig()
        for source, destination in self.algo_fields.items():
            value = getattr(algo, source, None)
            if value is None:
                value = getattr(defaults, source)
            config[destination] = (
                OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value
            )
        return config


def _build_mlp(mdp, config, spec):
    return Policy(
        mdp.obs_dim,
        mdp.goal_dim,
        mdp.codec.action_dim,
        hist=mdp.history_length,
        z_dim=int(spec["z_dim"]),
        hidden=tuple(spec["hidden"]),
        amp_dtype=config.amp_dtype,
        no_sync=config.no_sync,
    )


def _build_joint(mdp, config, spec):
    goal_frames = getattr(mdp, "goal_frames", None)
    if goal_frames is None:
        raise ValueError("JointTokenPolicy needs a task MDP with goal_frames")
    return JointTokenPolicy(
        mdp.obs_dim,
        mdp.goal_dim,
        goal_frames=goal_frames,
        hist=mdp.history_length,
        num_joints=mdp.codec.action_dim,
        dim=int(spec["dim"]),
        heads=int(spec["heads"]),
        ff_dim=int(spec["ff_dim"]),
        amp_dtype=config.amp_dtype,
        no_sync=config.no_sync,
    )


def _build_visual_parkour(mdp, config, spec):
    from unisupermimic_g1.visual.models.factory import build_visual_actor

    depth = getattr(mdp, "depth", None)
    depth_config = getattr(depth, "config", None)
    if depth_config is None:
        raise TypeError("visual_parkour needs a visual MDP with a configured depth encoder")
    image_shape = (int(depth_config.height), int(depth_config.width))
    actor = build_visual_actor(
        obs_dim=mdp.obs_dim,
        action_dim=mdp.codec.action_dim,
        history_length=mdp.history_length,
        image_shape=image_shape,
        latent_dim=int(spec["latent_dim"]),
        hidden_dims=tuple(spec["hidden"]),
        feature_dim=int(spec["feature_dim"]),
        latent_bc_weight=float(spec["latent_bc_weight"]),
        no_sync=config.no_sync,
    )
    actor.set_slot_mix({"motion": 0.5, "vision": 0.5})
    return actor


def _legacy_mlp(args, current):
    hidden = args.get("test_hidden_dims") or args["policy_hidden"]
    return {"z_dim": int(args["z_dim"]), "hidden": list(hidden)}


def _legacy_joint(args, current):
    widths = None if current else args.get("test_hidden_dims")
    return {
        "dim": widths[0] if widths else int(args.get("joint_dim", 192)),
        "heads": int(args.get("joint_heads", 4)),
        "ff_dim": widths[-1] if widths else int(args.get("joint_ff_dim", 512)),
    }


def _legacy_visual(args, current):
    del current
    return {
        "latent_dim": int(args.get("z_dim", 32)),
        "hidden": list(args.get("policy_hidden", (2048, 1024, 512, 256))),
        "feature_dim": int(args.get("depth_feature_dim", 128)),
        "latent_bc_weight": float(args.get("latent_bc_weight", 0.1)),
    }


POLICY_ARCHITECTURES = {
    "mlp": PolicyArchitecture(
        version=1,
        algo_fields={"z_dim": "z_dim", "policy_hidden": "hidden"},
        build=_build_mlp,
        legacy_config=_legacy_mlp,
    ),
    "joint": PolicyArchitecture(
        version=1,
        algo_fields={
            "joint_dim": "dim",
            "joint_heads": "heads",
            "joint_ff_dim": "ff_dim",
        },
        build=_build_joint,
        legacy_config=_legacy_joint,
    ),
    "visual_parkour": PolicyArchitecture(
        version=1,
        algo_fields={
            "z_dim": "latent_dim",
            "policy_hidden": "hidden",
            "depth_feature_dim": "feature_dim",
            "latent_bc_weight": "latent_bc_weight",
        },
        build=_build_visual_parkour,
        legacy_config=_legacy_visual,
    ),
}


def register_architecture(name: str, architecture: PolicyArchitecture) -> None:
    """Register a downstream architecture without changing the learner or evaluator."""
    if not name or name in POLICY_ARCHITECTURES:
        raise ValueError(f"Policy architecture already registered: {name!r}")
    if type(architecture.version) is not int or architecture.version <= 0:
        raise ValueError("Architecture version must be a positive integer")
    POLICY_ARCHITECTURES[name] = architecture


def get_architecture(name: str) -> PolicyArchitecture:
    """Return a named architecture, failing closed for unregistered names."""
    try:
        return POLICY_ARCHITECTURES[name]
    except KeyError as error:
        raise ValueError(f"Unknown policy architecture: {name!r}") from error


def architecture_algo_fields() -> tuple[str, ...]:
    """Return every built-in architecture's application-level shape fields."""
    return tuple(
        dict.fromkeys(
            field
            for architecture in POLICY_ARCHITECTURES.values()
            for field in architecture.algo_fields
        )
    )


def policy_descriptor(model_spec: Mapping[str, Any]) -> tuple[str, Mapping[str, Any]]:
    """Validate and return the policy name and config of a model specification."""
    if "policy" not in model_spec:
        raise ValueError("model_spec needs a 'policy' entry")
    descriptor = model_spec["policy"]
    if not isinstance(descriptor, Mapping) or set(descriptor) != {"name", "version", "config"}:
        raise ValueError("model_spec.policy needs name, version and config")
    architecture = get_architecture(str(descriptor["name"]))
    if type(descriptor["version"]) is not int:
        raise TypeError("model_spec.policy.version must be an integer")
    if descriptor["version"] != architecture.version:
        raise ValueError(
            f"Unsupported {descriptor['name']} architecture version: {descriptor['version']!r}"
        )
    if not isinstance(descriptor["config"], Mapping):
        raise TypeError("model_spec.policy.config must be a mapping")
    return str(descriptor["name"]), descriptor["config"]


def actor_factory_for_spec(model_spec: Mapping[str, Any]) -> ActorFactory:
    """Build a learner actor factory from a registered policy specification."""
    name, config = policy_descriptor(model_spec)
    architecture = get_architecture(name)

    def factory(mdp, learner_config):
        return architecture.build(mdp, learner_config, config)

    return factory


def model_spec_from_config(cfg: DictConfig) -> dict[str, Any]:
    """Resolve the run's model specification, including an optional explicit override."""
    override = OmegaConf.select(cfg, "model_spec")
    if override is not None:
        return cast(dict[str, Any], OmegaConf.to_container(override, resolve=True))
    name = str(OmegaConf.select(cfg, "algo.policy_type", default="mlp"))
    architecture = get_architecture(name)
    return {
        "policy": {
            "name": name,
            "version": architecture.version,
            "config": architecture.config_from_algo(cfg.algo),
        }
    }


def model_spec_from_checkpoint(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    """Read a model specification, decoding the architecture fields of older checkpoints."""
    saved = checkpoint.get("model_spec")
    if saved is not None:
        policy_descriptor(saved)
        return dict(saved)
    current = checkpoint.get("format") == CHECKPOINT_FORMAT
    args = checkpoint["config"] if current else checkpoint["args"]
    name = str(
        args.get("policy_type", "visual_parkour" if is_visual_checkpoint(checkpoint) else "mlp")
    )
    architecture = get_architecture(name)
    if architecture.legacy_config is None:
        raise ValueError(f"Checkpoint for {name!r} has no model_spec or legacy decoder")
    return {
        "policy": {
            "name": name,
            "version": architecture.version,
            "config": architecture.legacy_config(args, current),
        }
    }


def is_visual_checkpoint(checkpoint: Mapping[str, Any]) -> bool:
    """Identify visual checkpoints from their registered actor or task contract."""
    model_spec = checkpoint.get("model_spec")
    if isinstance(model_spec, Mapping):
        policy = model_spec.get("policy")
        if isinstance(policy, Mapping) and policy.get("name") == "visual_parkour":
            return True
    models = checkpoint.get("models")
    state = models.get("policy") if isinstance(models, Mapping) else checkpoint.get("pi")
    if isinstance(state, Mapping) and any(
        str(name).startswith("encoders.vision.") for name in state
    ):
        return True
    task = checkpoint.get("task")
    if not isinstance(task, Mapping):
        return False
    aux = task.get("aux")
    return (isinstance(aux, Mapping) and "terrain_id" in aux and "camera_noise" in aux) or int(
        task.get("goal_dim", 0) or 0
    ) > 1000


__all__ = [
    "POLICY_ARCHITECTURES",
    "PolicyArchitecture",
    "actor_factory_for_spec",
    "architecture_algo_fields",
    "get_architecture",
    "is_visual_checkpoint",
    "model_spec_from_checkpoint",
    "model_spec_from_config",
    "policy_descriptor",
    "register_architecture",
]
