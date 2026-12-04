"""Optional current hand-object geometry features for the Cube1 hybrid model."""

import torch
from torch import nn

from .codec import COMMAND_DIM, HYBRID_DELTA_DIM, STATE_DIM, STATE_SLICES, HybridStateCodec, matrix_to_quat
from .geometry import box_signed_distance
from .task_adapter import CubeTask


CONTACT_GEOMETRY_MODE = "hybrid-contact-geometry-v1"
BASE_DYNAMICS_DIM = CubeTask.dynamics_dim
LANDMARK_COUNT = 2 * 21
LANDMARK_POSITION_DIM = LANDMARK_COUNT * 3
CONTACT_GEOMETRY_DIM = LANDMARK_POSITION_DIM + LANDMARK_COUNT
CONTACT_DYNAMICS_DIM = BASE_DYNAMICS_DIM + CONTACT_GEOMETRY_DIM


def current_contact_geometry(x, geometry):
    """Return object-frame robot landmarks and their signed Box distances in metres."""
    if x.shape[-1] != STATE_DIM:
        raise ValueError("Contact geometry requires the current 134D physical state")
    wrist_position = x[..., STATE_SLICES["wrist_position"]].unflatten(-1, (2, 3))
    wrist_rotation = x[..., STATE_SLICES["wrist_rotation"]].unflatten(-1, (2, 3, 3))
    wrist_pose = torch.cat((wrist_position, matrix_to_quat(wrist_rotation)), dim=-1)
    points_world = geometry.landmarks(x[..., STATE_SLICES["finger_q"]], wrist_pose)
    object_position = x[..., STATE_SLICES["object_position"]]
    object_rotation = x[..., STATE_SLICES["object_rotation"]].unflatten(-1, (3, 3))
    offset = points_world - object_position[..., None, None, :]
    points_local = torch.einsum("...hpi,...ij->...hpj", offset, object_rotation)
    sdf = box_signed_distance(points_local, geometry.box_center, geometry.box_half_size)
    return torch.cat((points_local.flatten(-3), sdf.flatten(-2)), dim=-1)


class ContactGeometryDynamics:
    """Retain the physical context prefix used by the hybrid wrist integrator."""

    def __init__(self, geometry):
        self.geometry = geometry

    def __call__(self, x, simulator_context, auxiliary):
        base = CubeTask.dynamics(x, simulator_context, auxiliary)
        return torch.cat((base, current_contact_geometry(x, self.geometry)), dim=-1)


def _insert_geometry_columns(original, added=None):
    if original.shape[-1] != BASE_DYNAMICS_DIM + COMMAND_DIM:
        raise ValueError("Expected the original physical context followed by issued commands")
    if added is None:
        added = original.new_zeros((*original.shape[:-1], CONTACT_GEOMETRY_DIM))
    return torch.cat((original[..., :BASE_DYNAMICS_DIM], added, original[..., BASE_DYNAMICS_DIM:]), dim=-1)


def _widened_optimizer_state(state, weight):
    result = {}
    for name, value in state.items():
        if torch.is_tensor(value) and value.shape == weight.shape:
            result[name] = _insert_geometry_columns(value)
        elif torch.is_tensor(value) and value.numel() != 1:
            raise ValueError(f"Unsupported first-layer optimizer state shape for {name!r}")
        else:
            result[name] = value
    return result


@torch.no_grad()
def enable_contact_geometry(engine):
    """Widen an original hybrid WM without changing data, controls or other networks.

    Call once after loading an original checkpoint to migrate it, or before
    restoring a checkpoint already saved with CONTACT_GEOMETRY_MODE. Write that
    mode as the learned codec identity and keep the physical replay's identity.
    """
    task, wm = engine.task, engine.wm
    if getattr(task, "contact_geometry_mode", None) == CONTACT_GEOMETRY_MODE:
        return
    if (not isinstance(task, CubeTask) or not isinstance(task.codec, HybridStateCodec)
            or task.codec.geometry is None or wm.delta_dim != HYBRID_DELTA_DIM
            or task.dynamics_dim != BASE_DYNAMICS_DIM or task.command_dim != COMMAND_DIM):
        raise ValueError("Contact geometry migration requires the original Cube1 hybrid dynamics")
    linear = wm.net[0]
    if not isinstance(linear, nn.Linear) or linear.in_features != BASE_DYNAMICS_DIM + COMMAND_DIM:
        raise ValueError("Cannot migrate an unexpected world-model input layer")
    weight = linear.weight
    optimizers = [(optimizer, group, index) for optimizer in engine.optimizers_for("wm")
                  for group in optimizer.param_groups for index, parameter in enumerate(group["params"])
                  if parameter is weight]
    if len(optimizers) != 1:
        raise ValueError("First-layer weight must belong to exactly one world-model optimizer group")
    optimizer, group, index = optimizers[0]
    state = optimizer.state.get(weight)
    widened_state = None if state is None else _widened_optimizer_state(state, weight)
    widened_weight = nn.Parameter(_insert_geometry_columns(weight), requires_grad=weight.requires_grad)
    prior_var = torch.cat((wm.norm.var.new_full((LANDMARK_POSITION_DIM,), .05 ** 2),
                           wm.norm.var.new_full((LANDMARK_COUNT,), .02 ** 2)))
    widened_mean = _insert_geometry_columns(wm.norm.mean)
    widened_var = _insert_geometry_columns(wm.norm.var, prior_var)

    graph = getattr(engine, "wm_gradient_graph", None)
    if graph is not None:
        graph.reset()
    linear.weight = widened_weight
    linear.in_features = CONTACT_DYNAMICS_DIM + COMMAND_DIM
    group["params"][index] = widened_weight
    if widened_state is not None:
        del optimizer.state[weight]
        optimizer.state[widened_weight] = widened_state
    wm.norm.mean = widened_mean
    wm.norm.var = widened_var
    task.dynamics = ContactGeometryDynamics(task.codec.geometry)
    task.dynamics_dim = CONTACT_DYNAMICS_DIM
    task.contact_geometry_mode = CONTACT_GEOMETRY_MODE
    engine.step_wm = torch.compile(wm) if engine.cfg.compile else wm
    engine.wm_features = torch.compile(task.dynamics) if engine.cfg.compile_policy else task.dynamics
