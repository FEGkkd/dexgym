"""Scratch FP32 Delta models and fixed offline statistical normalization."""

import math

import torch
from torch import nn

from dexgym.algorithms.supermimic.dex_reference.common import RunningNorm, mlp

from ..codec import COMMAND_DIM, HYBRID_DELTA_DIM, STATE_DIM, STATE_SLICES, matrix_to_quat
from ..contact_geometry import CONTACT_DYNAMICS_DIM, current_contact_geometry
from .contact_head import CONTACT_FIELDS, CONTACT_HEAD, CONTACT_REGIONS, contact_targets, positive_weight, step_losses
from .delta_codec import GROUP_NAMES, GROUP_WIDTHS, GROUPS, DeltaCodec


WRIST_CONTEXT_DIM = 24
SIM_CONTEXT_DIM = 10


class HistoricalWorldFeatures(nn.Module):
    """The E.1 world-state, wrist history, physics, local geometry and issued input."""

    feature_dim = CONTACT_DYNAMICS_DIM + COMMAND_DIM
    mode = "world"
    control_error = False

    def __init__(self, geometry):
        super().__init__()
        self.geometry = geometry

    def forward(self, x, issued, aux, sim):
        return torch.cat((x, aux, sim, current_contact_geometry(x, self.geometry), issued), -1)


class BasicWorldModel(nn.Module):
    """Same SiLU/LayerNorm MLP and analytic wrists across the three Delta codecs."""

    def __init__(self, features, *, variant="d0", hidden=(2048, 2048, 2048), d1_velocity="semi_implicit",
                 input_std_floor=.01, mlp_bf16=False, contact_head=False):
        super().__init__()
        if not hidden or not all(isinstance(width, int) and width > 0 for width in hidden):
            raise ValueError("World-model hidden layers must have positive widths")
        if not math.isfinite(input_std_floor) or input_std_floor <= 0.:
            raise ValueError("Input normalization floor must be finite and positive")
        self.features = features
        self.variant = variant
        self.hidden = tuple(hidden)
        self.input_std_floor = input_std_floor
        self.mlp_bf16 = mlp_bf16
        self.codec = DeltaCodec(variant, d1_velocity)
        self.net = mlp(features.feature_dim, list(hidden), HYBRID_DELTA_DIM, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        # Optional auxiliary head on the last hidden layer: 12 region contact logits, then
        # 12 log1p peak normal forces. It is created after the trunk so that a model without
        # it keeps the historical parameter order and state-dict keys.
        self.contact_head = nn.Linear(self.hidden[-1], 2 * CONTACT_REGIONS) if contact_head else None
        if contact_head:
            self.register_buffer("contact_pos_weight", torch.ones(CONTACT_REGIONS))
        self.register_buffer("input_mean", torch.zeros(features.feature_dim))
        self.register_buffer("input_std", torch.ones(features.feature_dim))
        self.register_buffer("delta_mean", torch.zeros(HYBRID_DELTA_DIM))
        self.register_buffer("delta_std", torch.ones(HYBRID_DELTA_DIM))
        floors = torch.tensor([floor for _, width, floor in GROUPS for _ in range(width)])
        self.register_buffer("error_scale_floor", floors)
        self.register_buffer("error_scale", floors.clone())
        self.register_buffer("normalization_count", torch.zeros((), dtype=torch.long))
        identity = torch.eye(3).flatten()
        cold = torch.zeros(STATE_DIM)
        cold[STATE_SLICES["object_rotation"]] = identity
        cold[STATE_SLICES["wrist_rotation"]] = identity.repeat(2)
        self.register_buffer("_invalid_state_placeholder", cold, persistent=False)
        self.register_buffer("_invalid_aux_placeholder", torch.cat((torch.zeros(6), identity.repeat(2))),
                             persistent=False)

    def export_config(self):
        return dict(variant=self.variant, hidden=list(self.hidden), feature_mode=getattr(self.features, "mode", None),
                    control_error=getattr(self.features, "control_error", None), input_dim=self.features.feature_dim,
                    output_dim=HYBRID_DELTA_DIM, input_std_floor=self.input_std_floor,
                    d1_velocity=self.codec.velocity_integrator, d1_velocity_weight=self.codec.velocity_weight,
                    new_initialization="zero normalized state increment head",
                    error_floors={key: floor for key, _, floor in GROUPS},
                    output_coordinates=("world" if self.variant == "baseline" else "start object frame"),
                    error_coordinates="world, isotropic per object error group",
                    dtype="float32",
                    **({"mlp_dtype": "bfloat16"} if self.mlp_bf16 else {}),
                    **({"contact_head": dict(CONTACT_HEAD.to_dict(), regions=CONTACT_REGIONS,
                                             input="last hidden layer", outputs="logits, log1p peak normal N",
                                             contact_pos_weight=self.contact_pos_weight.tolist())}
                       if self.contact_head is not None else {}),
                    parameter_count=sum(parameter.numel() for parameter in self.parameters()))

    def target_delta(self, start, following):
        return self.codec.target(start, following)

    def decode_delta(self, start, physical_delta, issued, aux):
        return self.codec.integrate(start, physical_delta, issued, aux)

    def _mlp(self, normalized, contact):
        if not contact:
            return self.net(normalized), None
        hidden = self.net[:-1](normalized)
        return self.net[-1](hidden), self.contact_head(hidden)

    def _predict(self, x, issued, aux, sim, *, contact):
        with torch.autocast(device_type=x.device.type, enabled=False):
            x, issued, aux, sim = x.float(), issued.float(), aux.float(), sim.float()
            features = self.features(x, issued, aux, sim)
            normalized = (features - self.input_mean) / self.input_std
            if self.mlp_bf16 and x.is_cuda:
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                    prediction, head = self._mlp(normalized, contact)
            else:
                prediction, head = self._mlp(normalized, contact)
            delta = prediction.float() * self.delta_std + self.delta_mean
            state = self.decode_delta(x, delta, issued, aux)
            if not contact:
                return state
            logits, log_force = head.float().split(CONTACT_REGIONS, dim=-1)
            return state, logits, log_force

    def forward(self, x, issued, aux, sim):
        return self._predict(x, issued, aux, sim, contact=False)

    def forward_with_contact(self, x, issued, aux, sim):
        """Next state plus the auxiliary contact logits and log1p peak forces of this interval."""
        if self.contact_head is None:
            raise RuntimeError("This world model has no contact head")
        return self._predict(x, issued, aux, sim, contact=True)


def build_model(mujoco_model, variant="d0", feature_mode=None, control_error=True, hidden=(2048, 2048, 2048),
                *, d1_velocity="semi_implicit", input_std_floor=.01):
    """Build the selected scratch model from the actual simulator geometry."""
    from ..geometry import HandObjectGeometry

    geometry = HandObjectGeometry(mujoco_model)
    mode = feature_mode or ("world" if variant == "baseline" else "object")
    if mode == "world":
        if variant != "baseline":
            raise ValueError("Local Delta models require object- or palm-centric features")
        features = HistoricalWorldFeatures(geometry)
    else:
        from .state_features import StateFeatures

        features = StateFeatures(geometry, mode=mode, control_error=control_error)
    return BasicWorldModel(features, variant=variant, hidden=hidden, d1_velocity=d1_velocity,
                           input_std_floor=input_std_floor)


def _normalization_rows(batch, context_dim=SIM_CONTEXT_DIM):
    x, target, u, aux, sim = (batch[name] for name in ("x", "x1", "u", "aux", "sim"))
    batch_shape = x.shape[:-1]
    if (x.ndim not in (2, 3) or x.shape[-1] != STATE_DIM or target.shape != x.shape
            or u.shape != (*batch_shape, COMMAND_DIM) or aux.shape != (*batch_shape, WRIST_CONTEXT_DIM)
            or sim.shape not in ((len(x), context_dim), (*batch_shape, context_dim))):
        raise ValueError("Normalization requires measured B×134 or B×T×134 state pairs and associated issued commands")
    if x.ndim == 3 and sim.ndim == 2:
        sim = sim.unsqueeze(1).expand(*batch_shape, context_dim)
    valid = batch.get("mask", torch.ones_like(x[..., 0], dtype=torch.bool)).bool()
    if "full_step" in batch:
        valid = valid & batch["full_step"].bool()
    for field in (x, target, u, aux, sim):
        valid = valid & torch.isfinite(field).all(-1)
    return valid


def _normalization_data(batch, context_dim=SIM_CONTEXT_DIM):
    valid = _normalization_rows(batch, context_dim)
    x, target, u, aux, sim = (batch[name] for name in ("x", "x1", "u", "aux", "sim"))
    if x.ndim == 3 and sim.ndim == 2:
        sim = sim.unsqueeze(1).expand(*x.shape[:-1], sim.shape[-1])
    return tuple(field[valid].float() for field in (x, target, u, aux, sim))


@torch.no_grad()
def fit_normalizers(model, train_batches):
    """Fit a shared physical error scale and variant-specific input/target statistics, once."""
    if int(model.normalization_count) != 0:
        raise ValueError("Normalization is already frozen for this model")
    device = model.delta_mean.device
    features = RunningNorm(model.features.feature_dim).to(device)
    target = RunningNorm(HYBRID_DELTA_DIM).to(device)
    physical = RunningNorm(HYBRID_DELTA_DIM).to(device)
    physical_rows = 0
    contact_head = getattr(model, "contact_head", None) is not None
    contact_positive = torch.zeros(CONTACT_REGIONS, dtype=torch.float64, device=device)
    contact_rows = 0
    context_dim = getattr(model.features, "context_dim", SIM_CONTEXT_DIM)
    for batch in train_batches:
        if batch.get("split", "train") != "train":
            raise ValueError("Only the train split can fit the world-model normalizers")
        x, x1, u, aux, sim = (field.to(device) for field in _normalization_data(batch, context_dim))
        if contact_head:
            if any(name not in batch for name in CONTACT_FIELDS):
                raise ValueError("A contact-head world model needs contact labels in its prefill")
            rows = _normalization_rows(batch, context_dim)
            labels, _ = contact_targets({name: batch[name][rows].to(device) for name in CONTACT_FIELDS})
            contact_positive += labels.sum(0, dtype=torch.float64)
            contact_rows += len(labels)
        if not len(x):
            continue
        physical_rows += len(x)
        local = model.features(x, u, aux, sim)
        delta = model.target_delta(x, x1)
        error = model.codec.state_error(x, x1)
        valid = torch.isfinite(local).all(-1) & torch.isfinite(delta).all(-1) & torch.isfinite(error).all(-1)
        features.update_masked(local, valid)
        target.update_masked(delta, valid)
        physical.update_masked(error, valid)
    count = int(features.count)
    if not count:
        raise ValueError("No finite measured training transitions available for normalization")
    if count != physical_rows:
        raise FloatingPointError("Some measured finite rows did not produce finite normalization features or targets")
    input_std = features.var.clamp_min(0.).sqrt().clamp_min(model.input_std_floor)
    if getattr(model, "study_gravity_ramp", False):
        from .state_features import FEATURE_SLICES

        start = FEATURE_SLICES["physics_context"].start
        # The physical prefill uses 0g, so the gravity feature needs a known 1g scale.
        input_std[start:start + 3] = 9.81
    delta_std = target.var.clamp_min(0.).sqrt().maximum(model.error_scale_floor)
    groups = physical.var.clamp_min(0.).split(GROUP_WIDTHS)
    physical_std = torch.cat((*[group.sqrt() for group in groups[:2]],
                              *[group.mean().sqrt().expand_as(group) for group in groups[2:]]))
    error_std = physical_std.maximum(model.error_scale_floor)
    model.input_mean.copy_(features.mean)
    model.input_std.copy_(input_std)
    model.delta_mean.copy_(target.mean)
    model.delta_std.copy_(delta_std)
    model.error_scale.copy_(error_std)
    model.normalization_count.fill_(count)
    contact_report = {}
    if contact_head:
        rate = (contact_positive / max(contact_rows, 1)).float()
        model.contact_pos_weight.copy_(positive_weight(rate))
        contact_report = dict(contact_positive_rate=rate.tolist(), contact_pos_weight=model.contact_pos_weight.tolist())
    return dict(**contact_report, split="train", fitted_transitions=count, input_std_min=float(input_std.min()),
                input_std_max=float(input_std.max()), input_mean=features.mean.tolist(), input_std=input_std.tolist(),
                output_delta_mean=dict(zip(GROUP_NAMES, [value.tolist() for value in target.mean.split(GROUP_WIDTHS)],
                                           strict=True)),
                output_delta_scale=dict(zip(GROUP_NAMES, [value.tolist() for value in delta_std.split(GROUP_WIDTHS)],
                                            strict=True)),
                physical_error_scale=dict(zip(GROUP_NAMES, [value.tolist() for value in error_std.split(GROUP_WIDTHS)],
                                              strict=True)))


def _keypoints(geometry, state):
    position = state[..., STATE_SLICES["wrist_position"]].unflatten(-1, (2, 3))
    rotation = state[..., STATE_SLICES["wrist_rotation"]].unflatten(-1, (2, 3, 3))
    wrist = torch.cat((position, matrix_to_quat(rotation)), -1)
    return geometry.landmarks(state[..., STATE_SLICES["finger_q"]], wrist)


def rollout_loss(model, batch, *, geometry=None, keypoint_weight=0., return_rollout=False,
                 batched_keypoints=False, return_contact=False):
    """Train on true initial state and executed commands, recursively feeding only predictions.

    A world model with a contact head is also supervised, at every rollout step, on the
    measured per-region contact of that interval when the batch carries contact labels.
    With ``return_contact`` the open-loop contact logits and log1p forces are returned last.
    """
    source, measured, issued, aux, sim = (batch[name] for name in ("x", "x1", "u", "aux", "sim"))
    x, memory = source[:, 0], aux[:, 0]
    mask = batch["mask"].bool() & torch.isfinite(measured).all(-1) & torch.isfinite(issued).all(-1)
    if "full_step" in batch:
        mask &= batch["full_step"].bool()
    step_context = sim.ndim == 3
    finite_sim = torch.isfinite(sim).all(-1)
    if step_context:
        mask &= finite_sim
    initial = torch.isfinite(x).all(-1) & torch.isfinite(memory).all(-1)
    initial &= finite_sim[:, 0] if step_context else finite_sim
    mask = (mask & initial[:, None]).long().cummin(dim=1).values.bool()
    x = torch.where(initial[:, None], x, model._invalid_state_placeholder)
    memory = torch.where(initial[:, None], memory, model._invalid_aux_placeholder)
    if step_context:
        sim = torch.where((initial[:, None] & finite_sim)[..., None], sim, 1.)
    else:
        sim = torch.where(initial[:, None], sim, 1.)
    counts = mask.sum()
    grouped_sum = x.new_zeros(len(GROUP_NAMES))
    point_sum = x.new_zeros(())
    batch_points = batched_keypoints and bool(keypoint_weight)
    trajectory = [] if (return_rollout or batch_points) else None
    if keypoint_weight and geometry is None:
        geometry = model.features.geometry
    supervise_contact = (getattr(model, "contact_head", None) is not None
                         and all(name in batch for name in CONTACT_FIELDS))
    if return_contact and not supervise_contact:
        raise ValueError("Contact predictions need a contact-head world model and labelled windows")
    if supervise_contact:
        contact_truth, force_truth = contact_targets(batch)
        contact_sum, force_sum = x.new_zeros(()), x.new_zeros(())
        contact_outputs = []
    for tick in range(issued.shape[1]):
        valid = mask[:, tick]
        hold = torch.cat((x[:, :40], memory), -1)
        u = torch.where(valid[:, None], issued[:, tick], hold)
        context = sim[:, tick] if step_context else sim
        if supervise_contact:
            x, logits, log_force = model.forward_with_contact(x, u, memory, context)
            bce, force = step_losses(logits, log_force, contact_truth[:, tick], force_truth[:, tick], valid,
                                     model.contact_pos_weight)
            contact_sum, force_sum = contact_sum + bce, force_sum + force
            if return_contact:
                contact_outputs.append((logits, log_force))
        else:
            x = model(x, u, memory, context)
        if trajectory is not None:
            trajectory.append(x)
        memory = u[..., -WRIST_CONTEXT_DIM:]
        truth = torch.where(valid[:, None], measured[:, tick], x.detach())
        error = model.codec.state_error(x, truth) / model.error_scale
        groups = torch.stack([field.square().mean(-1) for field in error.split(GROUP_WIDTHS, dim=-1)], -1)
        grouped_sum = grouped_sum + torch.where(valid[:, None], groups, 0.).sum(0)
        if keypoint_weight and not batch_points:
            delta = (_keypoints(geometry, x) - _keypoints(geometry, truth)) / .004
            point_sum = point_sum + torch.where(valid, delta.square().sum(-1).mean((-2, -1)), 0.).sum()
    predictions = torch.stack(trajectory, dim=1) if trajectory is not None else None
    if batch_points:
        truth = torch.where(mask[..., None], measured, predictions.detach())
        delta = (_keypoints(geometry, predictions) - _keypoints(geometry, truth)) / .004
        point_sum = torch.where(mask, delta.square().sum(-1).mean((-2, -1)), 0.).sum()
    grouped = grouped_sum / counts.clamp_min(1)
    point = point_sum / counts.clamp_min(1)
    state = grouped.mean()
    loss = state + keypoint_weight * point
    metrics = {f"state_loss/{name}": value.detach()
               for name, value in zip(GROUP_NAMES, grouped.unbind(), strict=True)}
    if supervise_contact:
        contact_loss = contact_sum / counts.clamp_min(1)
        force_loss = force_sum / counts.clamp_min(1)
        loss = loss + CONTACT_HEAD.contact_weight * contact_loss + CONTACT_HEAD.force_weight * force_loss
        metrics.update(contact_loss=contact_loss.detach(), contact_force_loss=force_loss.detach(),
                       contact_positive_rate=(torch.where(mask[..., None], contact_truth, 0.).sum()
                                              / (counts * CONTACT_REGIONS).clamp_min(1)).detach())
    stats = dict(wm_loss=loss.detach(), state_loss=state.detach(), keypoint_loss=point.detach(),
                 valid_steps=counts.detach(), **metrics)
    result = (loss, stats)
    if return_rollout:
        result += (predictions, mask)
    if return_contact:
        logits, log_force = (torch.stack(values, dim=1) for values in zip(*contact_outputs, strict=True))
        result += ((logits, log_force),)
    return result
