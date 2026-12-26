"""Online actor layouts and migration of the surface-distance input columns."""

from hashlib import sha256
import json

import torch

from dexgym.algorithms.supermimic.dex_reference.common import RunningNorm
from dexgym.algorithms.supermimic.dex_reference.networks import Actor, Critic

from ..mdp import (ACTION_DIM, CAMERA_HISTORY, CAMERA_OBS, HAND_BRANCHES, HAND_ROLE_AHEAD, OBSERVATION_DIM, OBSERVATION_DIM_WITHOUT_SURFACE,
                   PREVIEW_FRAME_WIDTH, PREVIEW_WIDTH, TEACHER_OBS, without_surface_geometry)
from .object_points import OBJECT_POINTS, ObjectPointNet, architecture, through

# The privileged Teacher keeps the surface distances; the deployable layout drops them.
V1G_INPUT_DIM = OBSERVATION_DIM if TEACHER_OBS else OBSERVATION_DIM_WITHOUT_SURFACE


class V1GCritic(Critic):
    """Use the actor's layout (surface-free unless Teacher) on physical and imagined observations."""

    def __init__(self):
        super().__init__(V1G_INPUT_DIM, amp=False)
        self.object_points = ObjectPointNet(OBJECT_POINTS, self.net[0].out_features) if OBJECT_POINTS else None

    @staticmethod
    def simulation_input(obs):
        if obs.shape[-1] == V1G_INPUT_DIM:
            return obs
        return without_surface_geometry(obs)

    def forward(self, obs):
        if self.object_points is None:
            return super().forward(self.simulation_input(obs))
        obs = self.simulation_input(obs)
        return through(self.net, self.net[0](self.norm(obs)) + self.object_points(obs)).squeeze(-1)


def module_digest(state):
    digest = sha256()
    for name, tensor in sorted(state.items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(repr((name, array.shape, str(array.dtype))).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


class OnlineActor(Actor):
    def __init__(self, observation_dim=OBSERVATION_DIM, *, hidden=(512, 256, 128)):
        if observation_dim not in (OBSERVATION_DIM, OBSERVATION_DIM_WITHOUT_SURFACE):
            raise ValueError(f"Unknown Cube1 actor observation width: {observation_dim}")
        super().__init__(observation_dim, ACTION_DIM, hidden=hidden)
        self.observation_dim = observation_dim
        self.norm = RunningNorm(observation_dim, max_count=float("inf"))

    def simulation_input(self, full_observation):
        if self.observation_dim == OBSERVATION_DIM_WITHOUT_SURFACE:
            return without_surface_geometry(full_observation)
        return full_observation

    def simulation_action(self, full_observation):
        return self(self.simulation_input(full_observation))

    @classmethod
    def from_state_dict(cls, state):
        actor = cls(state["net.0.weight"].shape[-1])
        actor.load_state_dict(state)
        return actor


def migrate_actor_state(state):
    """Copy the retained input columns, treating removed normalized inputs as zero."""
    return dict(state) | {
        name: without_surface_geometry(state[name])
        for name in ("net.0.weight", "norm.mean", "norm.var")
    }


# Camera-only revision: object velocity inputs carry nothing and the measured pose history is appended.
_LEGACY_WIDTH = OBSERVATION_DIM_WITHOUT_SURFACE - PREVIEW_WIDTH - (CAMERA_HISTORY * 18 if CAMERA_OBS else 0)
_OBJECT_TWIST = slice(119, 125)
_RELATIVE_OBJECT = slice(125, 143)


def widen_for_camera(modules, optimizers):
    """Map legacy actor and critic tensors onto the camera layout: dropped velocity and new history inputs
    start with zero weights, the history normalizer starts from the current relative object pose statistics."""
    if not CAMERA_OBS or modules["actor"]["norm.mean"].numel() != _LEGACY_WIDTH:
        return False
    extra = OBSERVATION_DIM_WITHOUT_SURFACE - _LEGACY_WIDTH
    for name in ("actor", "critic"):
        state = modules[name]
        weight = state["net.0.weight"].clone()
        weight[:, _OBJECT_TWIST] = 0.
        state["net.0.weight"] = torch.cat((weight, weight.new_zeros(len(weight), extra)), dim=-1)
        mean, var = state["norm.mean"].clone(), state["norm.var"].clone()
        mean[_OBJECT_TWIST], var[_OBJECT_TWIST] = 0., 1.
        state["norm.mean"] = torch.cat((mean, mean[_RELATIVE_OBJECT].repeat(CAMERA_HISTORY)))
        state["norm.var"] = torch.cat((var, var[_RELATIVE_OBJECT].repeat(CAMERA_HISTORY)))
        optimizer = optimizers[name]
        first = optimizer["param_groups"][0]["params"][0]
        slots = optimizer["state"].get(first, {})
        for key, value in list(slots.items()):
            if isinstance(value, torch.Tensor) and value.ndim == 2:
                value = value.clone()
                value[:, _OBJECT_TWIST] = 0.
                slots[key] = torch.cat((value, value.new_zeros(len(value), extra)), dim=-1)
    return True


# Finger, wrist and object tracking-error columns of the surface-free layout: one preview frame mirrors them.
_TRACKING_ERROR = slice(378, 378 + PREVIEW_FRAME_WIDTH)


def widen_for_preview(modules, optimizers):
    """Append the goal-preview inputs to a learner trained without them: zero weights (the same function at the
    start), normalizers seeded from the matching tracking-error columns, widened by the look-ahead."""
    if not PREVIEW_WIDTH or modules["actor"]["norm.mean"].numel() != OBSERVATION_DIM_WITHOUT_SURFACE - PREVIEW_WIDTH:
        return False
    if TEACHER_OBS:
        raise ValueError("The preview migration covers the deployable (surface-free, non-Teacher) layout")
    frames = PREVIEW_WIDTH // PREVIEW_FRAME_WIDTH
    for name in ("actor", "critic"):
        state = modules[name]
        weight = state["net.0.weight"]
        state["net.0.weight"] = torch.cat((weight, weight.new_zeros(len(weight), PREVIEW_WIDTH)), dim=-1)
        mean, var = state["norm.mean"], state["norm.var"]
        state["norm.mean"] = torch.cat((mean, *(mean[_TRACKING_ERROR] * (k + 2) for k in range(frames))))
        state["norm.var"] = torch.cat((var, *(var[_TRACKING_ERROR] * (k + 2) ** 2 for k in range(frames))))
        optimizer = optimizers[name]
        first = optimizer["param_groups"][0]["params"][0]
        slots = optimizer["state"].get(first, {})
        for key, value in list(slots.items()):
            if isinstance(value, torch.Tensor) and value.ndim == 2:
                slots[key] = torch.cat((value, value.new_zeros(len(value), PREVIEW_WIDTH)), dim=-1)
    return True


# Object velocity tracking error columns of the surface-free layout (goal twist - observed twist).
_OBJECT_TWIST_ERROR = slice(436, 442)


def enable_true_object_twist(modules, optimizers):
    """Move a camera-trained actor and critic onto ground-truth object twist without changing either function.

    Camera training saw zero twist v, so the twist-error columns carried the goal twist g. With the true twist they
    carry e = g - v. Giving the twist columns the error columns' weights and normalizer, and centering the error
    columns at zero, keeps W (e - 0) / s + W (v - m) / s = W (g - m) / s, the camera-trained input term.
    """
    for name in ("actor", "critic"):
        state = modules[name]
        mean, var = state["norm.mean"].clone(), state["norm.var"].clone()
        if mean.numel() != OBSERVATION_DIM_WITHOUT_SURFACE or bool(var[_OBJECT_TWIST].any()):
            raise ValueError(f"The {name} is not a camera-trained surface-free layout with unused twist columns")
        weight = state["net.0.weight"].clone()
        weight[:, _OBJECT_TWIST] = weight[:, _OBJECT_TWIST_ERROR]
        mean[_OBJECT_TWIST], var[_OBJECT_TWIST] = mean[_OBJECT_TWIST_ERROR], var[_OBJECT_TWIST_ERROR]
        mean[_OBJECT_TWIST_ERROR] = 0.
        state["net.0.weight"], state["norm.mean"], state["norm.var"] = weight, mean, var
        optimizer = optimizers[name]
        first = optimizer["param_groups"][0]["params"][0]
        slots = optimizer["state"].get(first, {})
        for key, value in list(slots.items()):
            if isinstance(value, torch.Tensor) and value.ndim == 2:
                value = value.clone()
                value[:, _OBJECT_TWIST] = value[:, _OBJECT_TWIST_ERROR]
                slots[key] = value


def migrate_actor_optimizer(state):
    """Slice the AdamW moments of the first linear weight in parameter order."""
    first_weight = state["param_groups"][0]["params"][0]
    slots = state["state"].get(first_weight)
    if slots is None:
        return state
    retained = {
        key: without_surface_geometry(value) if isinstance(value, torch.Tensor) and value.ndim > 0 else value
        for key, value in slots.items()
    }
    return dict(state) | {"state": dict(state["state"]) | {first_weight: retained}}


V1G_ACTOR_LR = 1e-4
V1G_ACTOR_ARCHITECTURE = {
    "input_dim": V1G_INPUT_DIM,
    "hidden_dims": [1024, 512, 256],
    "output_dim": ACTION_DIM,
    "hidden_activation": "ELU",
    "output_activation": "Tanh",
    "normalization": {"type": "RunningNorm", "eps": 1e-2, "max_count": None},
}
if HAND_BRANCHES:
    V1G_ACTOR_ARCHITECTURE |= {"hidden_dims": [768, 512, 256], "branches": "one per hand", "message_dim": 64,
                               "role_controls_ahead": list(HAND_ROLE_AHEAD)}
PLAIN_ACTOR_ARCHITECTURE = V1G_ACTOR_ARCHITECTURE
if OBJECT_POINTS:
    V1G_ACTOR_ARCHITECTURE = PLAIN_ACTOR_ARCHITECTURE | {"object_points": architecture(OBJECT_POINTS)}


class V1GActor(OnlineActor):
    """One remote-controller policy with one normalizer shared across the reference."""

    def __init__(self, object_points=OBJECT_POINTS):
        super().__init__(V1G_INPUT_DIM, hidden=(1024, 512, 256))
        if HAND_BRANCHES:
            from .hand_branches import two_hand_network

            self.net = two_hand_network(include_surface=TEACHER_OBS)
        self.object_points = ObjectPointNet(object_points, self.net[0].out_features) if object_points else None

    def forward(self, obs):
        if self.object_points is None:
            return super().forward(obs)
        return torch.tanh(through(self.net, self.net[0](self.norm(obs)) + self.object_points(obs)))

    @classmethod
    def from_state_dict(cls, state):
        """A saved policy brings its object's points along, whatever DEXGYM_OBJECT_POINTS says."""
        points = state.get("object_points.points") if isinstance(state, dict) else None
        actor = cls(0 if points is None else len(points))
        expected = actor.state_dict()
        if not isinstance(state, dict) or set(state) != set(expected):
            raise ValueError("V1-G actor state must contain exactly the MLP and RunningNorm")
        for name, value in state.items():
            if (not isinstance(value, torch.Tensor) or value.shape != expected[name].shape
                    or value.dtype != expected[name].dtype or not torch.isfinite(value).all()):
                raise ValueError(f"Invalid V1-G actor tensor {name}")
        if (state["norm.var"] < 0).any() or state["norm.count"] < 0:
            raise ValueError("V1-G RunningNorm variance and count must be nonnegative")
        if points is not None and not points.any():
            raise ValueError("The policy has no object points")
        actor.load_state_dict(state)
        return actor


def v1g_task_fingerprint(metadata):
    contract = {name: metadata[name] for name in (
        "task_version", "actor_architecture", "physical_identity", "reward_config",
        "reset", "collection_exploration", "training_smoke",
    )}
    encoded = json.dumps(contract, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode()).hexdigest()


def v1g_actor_metadata(identity, iteration):
    metadata = dict(
        iteration=iteration, task_version=identity["task_version"], actor_architecture=identity["actor_architecture"],
        physical_identity=identity["physical"], reward_config=identity["reward"], reset=identity["reset"],
        collection_exploration=identity["collection_exploration"], training_smoke=identity["training_smoke"],
    )
    metadata["task_fingerprint"] = v1g_task_fingerprint(metadata)
    return metadata


def _saved_architecture(state):
    points = state.get("object_points.points") if isinstance(state, dict) else None
    return PLAIN_ACTOR_ARCHITECTURE if points is None else PLAIN_ACTOR_ARCHITECTURE | {"object_points": architecture(len(points))}


def load_v1g_actor(path):
    """Load just a V1-G policy and its immutable training task identity on CPU."""
    from .v1g_contract import STUDY_TASKS, TASK_VERSION

    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(bundle, dict) or set(bundle) != {"metadata", "actor_state_dict"}:
        raise ValueError("Expected a V1-G actor-only checkpoint")
    metadata = bundle["metadata"]
    task_versions = (TASK_VERSION, *STUDY_TASKS.values())
    registered = (*task_versions, *(f"{name}-G1500" for name in task_versions))
    if (not isinstance(metadata, dict) or metadata.get("task_version") not in registered
            or metadata.get("actor_architecture") != _saved_architecture(bundle["actor_state_dict"])
            or type(metadata.get("training_smoke")) is not bool
            or type(metadata.get("iteration")) is not int or metadata["iteration"] < 0):
        raise ValueError("Invalid V1-G checkpoint task version, actor architecture, or iteration")
    try:
        expected_fingerprint = v1g_task_fingerprint(metadata)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("Incomplete V1-G checkpoint task identity") from error
    if metadata.get("task_fingerprint") != expected_fingerprint:
        raise ValueError("V1-G checkpoint task fingerprint differs from its metadata")
    return V1GActor.from_state_dict(bundle["actor_state_dict"]).eval(), metadata
