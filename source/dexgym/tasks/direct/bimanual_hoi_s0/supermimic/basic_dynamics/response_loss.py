"""Absolute and measured action-response supervision for the fixed D0 model."""

import math

import torch
from torch.nn import functional as F

from ..codec import COMMAND_DIM, STATE_DIM, STATE_SLICES, rotation_delta
from .delta_codec import GROUP_NAMES
from .state_features import SIM_CONTEXT_DIM, WRIST_CONTEXT_DIM
from .world_model import rollout_loss


RESPONSE_FIELDS = (
    "object_position", "object_rotation", "object_linear_velocity", "object_angular_velocity",
)
# Full plus/minus differences in m, rad, m/s and rad/s. The scale is never
# fitted on evaluation data or driven arbitrarily low by a weak physical label.
RESPONSE_SCALE_FLOORS = (.0001, math.radians(.1), .01, .10)
RESPONSE_HORIZONS = (1, 2, 4)


def object_response(plus, minus):
    """Return (..., p/R/v/w, XYZ) signed responses in the common world frame."""
    position, rotation, velocity, angular = (STATE_SLICES[name] for name in RESPONSE_FIELDS)
    rotation_plus = plus[..., rotation].unflatten(-1, (3, 3))
    rotation_minus = minus[..., rotation].unflatten(-1, (3, 3))
    return torch.stack((plus[..., position] - minus[..., position], rotation_delta(rotation_minus, rotation_plus),
                        plus[..., velocity] - minus[..., velocity], plus[..., angular] - minus[..., angular]), dim=-2)


def _branch_batch(pair):
    state, previous, sim, issued, measured = (pair[name] for name in ("x", "aux", "sim", "u", "x1"))
    if issued.ndim != 4 or issued.shape[2:] != (2, COMMAND_DIM):
        raise ValueError("Pair commands must be B×H×(+,-)×64 issued positions and wrist poses")
    count, steps = issued.shape[:2]
    if (count < 1 or steps < 1 or state.shape != (count, STATE_DIM)
            or previous.shape != (count, WRIST_CONTEXT_DIM) or sim.shape != (count, SIM_CONTEXT_DIM)
            or measured.shape != (count, steps, 2, STATE_DIM)
            or any(pair[name].shape != (count, steps) for name in ("mask", "smooth", "switch", "excited"))
            or pair["strong"].shape != (count, steps, len(RESPONSE_FIELDS))):
        raise ValueError("Paired states, physical context, and response labels must match the issued-command layout")

    # Bad data in either physical branch disqualifies both branches from this
    # tick onward. rollout_loss applies the same prefix check as ordinary replay.
    full = pair["mask"].bool() & torch.isfinite(issued).all(dim=(-1, -2)) & torch.isfinite(measured).all(dim=(-1, -2))

    def initial(value):
        return value[:, None].expand(-1, 2, -1).flatten(0, 1)

    return dict(x=initial(state)[:, None].expand(-1, steps, -1),
                aux=initial(previous)[:, None].expand(-1, steps, -1), sim=initial(sim),
                u=issued.transpose(1, 2).flatten(0, 1), x1=measured.transpose(1, 2).flatten(0, 1),
                mask=full[:, None].expand(-1, 2, -1).flatten(0, 1))


def _response_terms(predicted, measured, valid, pair, horizons):
    def endpoints(values):
        # Static slices avoid moving a CPU index into CUDA Graph capture.
        return torch.stack([values[:, step - 1] for step in horizons], dim=1)

    predicted, measured, valid = endpoints(predicted), endpoints(measured), endpoints(valid)
    measured = torch.where(valid[..., None], measured.detach(), predicted.detach())
    response = object_response(predicted[..., 0, :], predicted[..., 1, :])
    truth = object_response(measured[..., 0, :], measured[..., 1, :])
    scales = torch.stack([truth[..., channel, :].norm(dim=-1).clamp_min(floor)
                          for channel, floor in enumerate(RESPONSE_SCALE_FLOORS)], dim=-1)
    distance = (response - truth).norm(dim=-1) / scales
    error = F.smooth_l1_loss(distance, torch.zeros_like(distance), reduction="none")
    eligible = (valid.all(-1) & endpoints(pair["excited"].bool()))[..., None] & endpoints(pair["strong"].bool())
    smooth, switch = endpoints(pair["smooth"].bool()), endpoints(pair["switch"].bool())
    modes = {"smooth": smooth & ~switch, "switch": switch & ~smooth}
    bins, present = [], []
    metrics = {}
    for mode, label in modes.items():
        mask = eligible & label[..., None]
        counts = mask.sum(0)
        average = torch.where(mask, error, 0.).sum(0) / counts.clamp_min(1)
        bins.append(average.sum())
        present.append((counts > 0).sum())
        metrics[f"pair_{mode}_responses"] = counts.sum()
        for row, horizon in enumerate(horizons):
            for column, name in enumerate(RESPONSE_FIELDS):
                group = f"{mode}/h{horizon}/{name}"
                metrics[f"pair_count/{group}"] = counts[row, column]
                metrics[f"pair_response/{group}"] = average[row, column].detach()
    # Balance available horizon/channel cells and keep switch supervision
    # separate from the smooth-response statistics used for qualification.
    response_loss = sum(bins) / sum(present).clamp_min(1)
    return response_loss, metrics


def _paired_components(model, pair, *, keypoint_weight, horizons):
    batch = _branch_batch(pair)
    if (not horizons or tuple(sorted(set(horizons))) != tuple(horizons)
            or horizons[0] < 1 or horizons[-1] > pair["u"].shape[1]):
        raise ValueError("Response horizons must be increasing positive endpoints within the pair window")
    absolute, stats, predicted, valid = rollout_loss(model, batch, keypoint_weight=keypoint_weight, return_rollout=True)
    count = pair["x"].shape[0]
    predicted = predicted.unflatten(0, (count, 2)).transpose(1, 2)
    valid = valid.unflatten(0, (count, 2)).transpose(1, 2)
    response, metrics = _response_terms(predicted, pair["x1"], valid, pair, horizons)
    return absolute, response, stats, metrics


def _pair_metrics(absolute, response, response_weight, stats, metrics):
    return dict(pair_absolute_loss=absolute.detach(), pair_response_loss=response.detach(),
                pair_response_applied=(response_weight * response).detach(), pair_valid_steps=stats["valid_steps"],
                pair_state_loss=stats["state_loss"], pair_keypoint_loss=stats["keypoint_loss"], **metrics)


def paired_response_loss(model, pair, *, keypoint_weight=.05, response_weight=.1, horizons=RESPONSE_HORIZONS):
    """Score same-snapshot branches using measured states and true issued commands."""
    if not math.isfinite(response_weight) or response_weight < 0:
        raise ValueError("Response loss weight must be finite and nonnegative")
    absolute, response, stats, metrics = _paired_components(model, pair, keypoint_weight=keypoint_weight, horizons=horizons)
    return absolute + response_weight * response, _pair_metrics(absolute, response, response_weight, stats, metrics)


def targeted_rollout_loss(model, ordinary, pair, *, keypoint_weight=.05, response_weight=.1, horizons=RESPONSE_HORIZONS):
    """Keep identical absolute supervision across arms and switch only the paired response weight."""
    if not math.isfinite(response_weight) or response_weight < 0:
        raise ValueError("Response loss weight must be finite and nonnegative")
    ordinary_loss, state_stats = rollout_loss(model, ordinary, keypoint_weight=keypoint_weight)
    pair_loss, response, pair_stats, metrics = _paired_components(model, pair, keypoint_weight=keypoint_weight, horizons=horizons)
    ordinary_count, pair_count = state_stats["valid_steps"], pair_stats["valid_steps"]
    total_count = ordinary_count + pair_count

    def pooled(first, second):
        return (first * ordinary_count + second * pair_count) / total_count.clamp_min(1)

    absolute = pooled(ordinary_loss, pair_loss)
    total = absolute + response_weight * response
    stats = {name: pooled(state_stats[name], pair_stats[name]) for name in
             ("state_loss", "keypoint_loss", *(f"state_loss/{group}" for group in GROUP_NAMES))}
    stats.update(wm_loss=total.detach(), valid_steps=total_count, ordinary_absolute_loss=ordinary_loss.detach(),
                 ordinary_valid_steps=ordinary_count)
    stats.update(_pair_metrics(pair_loss, response, response_weight, pair_stats, metrics))
    return total, stats
