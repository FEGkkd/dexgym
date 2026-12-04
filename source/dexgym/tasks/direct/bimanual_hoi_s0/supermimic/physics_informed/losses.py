"""Measured per-hand wrench, impulse, and matched response objectives."""

import torch
from torch.nn import functional as F

from ...physics.wrist_control import CONTROL_DT, SUBSTEPS
from ..codec import DELTA_SLICES
from ..qualification import OBJECT_RESPONSE_FLOORS
from .model import SEGMENTS


def group_wrench_targets(wrench_10, valid_10, *, segments, contact_10=None):
    """Convert ten 2 ms measurements into temporally matched mean wrench labels."""
    if segments not in SEGMENTS or wrench_10.shape[-3:] != (SUBSTEPS, 2, 6):
        raise ValueError("Expected ten per-hand world wrenches and K=1/2/5/10")
    shape = wrench_10.shape[:-1]
    if valid_10.shape == shape[:-1]:
        valid = valid_10[..., None].expand(shape)
    elif valid_10.shape == shape:
        valid = valid_10
    else:
        raise ValueError("Validity must label each substep, optionally per hand")
    valid = valid.bool() & torch.isfinite(wrench_10).all(-1)
    if contact_10 is None:
        loaded = wrench_10.ne(0.).any(-1).to(wrench_10.dtype)
    else:
        if contact_10.shape != shape:
            raise ValueError("Measured contact labels must specify both hands at every substep")
        loaded = contact_10.to(wrench_10.dtype)
        valid &= torch.isfinite(loaded) & (loaded >= 0.) & (loaded <= 1.)
    steps = SUBSTEPS // segments
    grouped_valid = valid.unflatten(-2, (segments, steps)).all(-2)
    finite_wrench = torch.where(valid[..., None], wrench_10, 0.)
    target = finite_wrench.unflatten(-3, (segments, steps)).mean(-3)
    loaded_fraction = torch.where(valid, loaded, 0.).unflatten(-2, (segments, steps)).mean(-2)
    return (torch.where(grouped_valid[..., None], target, 0.), grouped_valid,
            torch.where(grouped_valid, loaded_fraction, 0.))


def _masked_mean(value, mask):
    return torch.where(mask, value, 0.).sum() / mask.sum().clamp_min(1)


def _bilateral_mean(value, mask):
    """Equal contribution from available hands even on task windows dominated by one hand."""
    axes = tuple(range(value.ndim - 1))
    masked = torch.where(mask, value, 0.)
    total = masked.sum(axes) if axes else masked
    count = mask.sum(axes) if axes else mask
    return (total / count.clamp_min(1)).sum() / (count > 0).sum().clamp_min(1)


def _normalized_wrench_terms(predicted, reference, valid, force_scale, torque_scale):
    target = torch.where(valid[..., None], reference, predicted.detach())
    error = predicted - target
    position, rotation = error.split(3, -1)
    force = F.smooth_l1_loss(position / force_scale, torch.zeros_like(position), reduction="none").mean(-1)
    torque = F.smooth_l1_loss(rotation / torque_scale, torch.zeros_like(rotation), reduction="none").mean(-1)
    return force, torque


def wrench_loss(aux, target, valid, *, contact=None, force_scale=1., torque_scale=.03,
                impulse_weight=.25, contact_weight=.10, no_contact_weight=.15, residual_weight=.04):
    """Separate loaded, unloaded, and complete-interval supervision in SI units."""
    prediction = aux["wrench"]
    if prediction.shape != target.shape or valid.shape != target.shape[:-1]:
        raise ValueError("Prediction and supervision must share the K×2×6 wrench layout")
    if contact is None:
        contact = target.ne(0).any(-1).to(target.dtype)
    if contact.shape != valid.shape:
        raise ValueError("Per-hand contact fractions must match each labelled wrench segment")
    valid = valid.bool() & torch.isfinite(target).all(-1) & torch.isfinite(contact)
    valid &= (contact >= 0.) & (contact <= 1.)
    loaded = valid & (contact > 0.)
    unloaded = valid & ~loaded
    force, torque = _normalized_wrench_terms(prediction, target, valid, force_scale, torque_scale)
    force_loss, torque_loss = _bilateral_mean(force, loaded), _bilateral_mean(torque, loaded)
    false_force, false_torque = _normalized_wrench_terms(prediction, torch.zeros_like(target), unloaded,
                                                         force_scale, torque_scale)
    false_load = _bilateral_mean(false_force + false_torque, unloaded)
    contact_target = torch.where(valid, contact, 0.)
    logits = aux["wrench_contact_logits"]
    binary_error = F.binary_cross_entropy_with_logits(logits, contact_target.to(logits.dtype), reduction="none")
    contact_loss = .5 * (_bilateral_mean(binary_error, loaded) + _bilateral_mean(binary_error, unloaded))

    dt = CONTROL_DT / prediction.shape[-3]
    measured_impulse = torch.where(valid[..., None], target, 0.).sum(dim=-3) * dt
    predicted_impulse = prediction.sum(dim=-3) * dt
    complete_hand = valid.all(-2)
    impulse_force, impulse_torque = _normalized_wrench_terms(
        predicted_impulse, measured_impulse, complete_hand, force_scale * CONTROL_DT, torque_scale * CONTROL_DT,
    )
    impulse_loaded = complete_hand & loaded.any(-2)
    impulse_unloaded = complete_hand & ~impulse_loaded
    impulse = (_bilateral_mean(impulse_force + impulse_torque, impulse_loaded)
               + no_contact_weight * _bilateral_mean(impulse_force + impulse_torque, impulse_unloaded))

    residual = aux["residual_wrench"]
    complete_segment = valid.all(-1)
    any_loaded = loaded.any(-1)
    residual_force = residual[..., :3].norm(dim=-1)
    residual_torque = residual[..., 3:].norm(dim=-1)
    penalty = (residual[..., :3] / .20).square().sum(-1) + (residual[..., 3:] / .005).square().sum(-1)
    residual_loss = _masked_mean(penalty, complete_segment) + _masked_mean(penalty, complete_segment & ~any_loaded)
    residual_complete = complete_segment.all(-1)
    residual_impulse = residual.sum(dim=-2) * dt
    real_net_impulse = measured_impulse.sum(dim=-2)
    linear_norm = residual_impulse[..., :3].norm(dim=-1)
    angular_norm = residual_impulse[..., 3:].norm(dim=-1)
    real_linear = real_net_impulse[..., :3].norm(dim=-1)
    real_angular = real_net_impulse[..., 3:].norm(dim=-1)
    loss = (force_loss + torque_loss + no_contact_weight * false_load + contact_weight * contact_loss
            + impulse_weight * impulse + residual_weight * residual_loss)
    stats = dict(
        wrench_force=force_loss, wrench_torque=torque_loss, wrench_no_contact=false_load,
        wrench_contact_classification=contact_loss, wrench_temporal_impulse=impulse, residual_regularization=residual_loss,
        loaded_segments_by_hand=loaded.flatten(0, -2).sum(0), loaded_segments=loaded.sum(),
        valid_segments=valid.sum(), no_contact_segments=unloaded.sum(),
        residual_impulse_ns=_masked_mean(linear_norm, residual_complete),
        residual_angular_impulse_nms=_masked_mean(angular_norm, residual_complete),
        residual_linear_impulse_ratio=_masked_mean(linear_norm / real_linear.clamp_min(.0001), residual_complete),
        residual_angular_impulse_ratio=_masked_mean(angular_norm / real_angular.clamp_min(.000002), residual_complete),
        no_contact_residual_force_n=_masked_mean(residual_force, complete_segment & ~any_loaded),
        no_contact_residual_torque_nm=_masked_mean(residual_torque, complete_segment & ~any_loaded),
    )
    return loss, {key: value.detach() for key, value in stats.items()}


def _momentum_model(engine):
    dynamic = getattr(engine.wm, "rigid_body", None)
    if dynamic is None:
        dynamic = getattr(engine, "_pair_momentum_model", None)
    if dynamic is None:
        from .rigid_body_dynamics import RigidBodyDynamics, RigidBodySpec

        spec = RigidBodySpec.from_model(engine.task.physical.model, body_name="cube1")
        dynamic = RigidBodyDynamics(spec).to(engine.device)
        engine._pair_momentum_model = dynamic
    return dynamic


def _relative_vector_loss(prediction, target, valid, floor):
    clean = torch.where(valid[..., None], target, prediction.detach())
    error = prediction - clean
    scale = clean.square().sum(dim=-1).clamp_min(floor ** 2)
    return _masked_mean(error.square().sum(dim=-1) / scale, valid)


def _rollout_pair(engine, start, auxiliary, sim, issued, valid):
    task = engine.task
    count, window = issued.shape[:2]
    x = start.repeat_interleave(2, dim=0)
    auxiliary = auxiliary.repeat_interleave(2, dim=0)
    sim = sim.repeat_interleave(2, dim=0)
    states, extras = [], []
    predict_aux = getattr(engine.wm, "forward_with_aux", None)
    for tick in range(window):
        command = issued[:, tick].flatten(0, 1)
        # Never feed an invalid physical command (possibly non-finite) into
        # the neural model. Cumulative validity makes these hold steps unscored.
        live = valid[:, tick].flatten()
        hold = torch.cat((x[..., :40], auxiliary), -1)
        command = torch.where(live[:, None], command, hold)
        context = task.dynamics(x, sim, auxiliary)
        if predict_aux is None:
            x, _ = engine.step_wm(x, command, context)
        else:
            x, _, local = predict_aux(x, command, context)
            extras.append({key: value.unflatten(0, (count, 2)) for key, value in local.items()})
        states.append(x.unflatten(0, (count, 2)))
        auxiliary = task.replay_auxiliary(auxiliary, command)
    stacked = {key: torch.stack([step[key] for step in extras], 1) for key in extras[0]} if extras else None
    return torch.stack(states, 1), stacked


def paired_rollout_loss(engine, data, *, state_weight=1., wrench_weight=.25, keypoint_weight=.05,
                        response_weight=.25, momentum_weight=.10, wrench_response_weight=.10):
    """Fit paired physical branches and differences using executed, never future-derived, commands."""
    task = engine.task
    issued, measured, valid = (data[name] for name in ("issued", "state", "valid"))
    support = data["response_valid"]
    if (issued.ndim != 4 or issued.shape[2:] != (2, 64) or not 1 <= issued.shape[1] <= 8
            or measured.shape != (*issued.shape[:-1], 134) or valid.shape != issued.shape[:-1]
            or support.shape != issued.shape[:-1]):
        raise ValueError("Paired dynamics requires B×T×(plus, minus) branches and measured translation/rotation support")
    sim = data.get("sim", task.simulator_context[:1].expand(len(issued), -1))
    valid = valid.bool() & torch.isfinite(measured).all(-1) & torch.isfinite(issued).all(-1)
    valid = valid.long().cummin(dim=1).values.bool()
    predicted, aux = _rollout_pair(engine, data["start"], data["auxiliary"], sim, issued, valid)
    truth = torch.where(valid[..., None], measured, predicted.detach())
    scale = torch.maximum(engine.wm.delta_norm.std(), engine.wm.error_floor)
    each, groups = task.world_model_state_loss(task.codec.difference(predicted, truth), scale)
    state = _masked_mean(each, valid)
    keypoint = _masked_mean(task.world_model_pose_loss(predicted, truth), valid) if keypoint_weight else state.new_zeros(())
    response_valid = support.bool() & valid.all(-1)[..., None]
    model_delta = task.codec.difference(predicted[..., 1, :], predicted[..., 0, :])
    physical_delta = task.codec.difference(truth[..., 1, :], truth[..., 0, :])
    response = {}
    for axis, (name, floor) in enumerate(OBJECT_RESPONSE_FLOORS.items()):
        component = DELTA_SLICES[name]
        response[name] = _relative_vector_loss(model_delta[..., component], physical_delta[..., component],
                                               response_valid[..., axis], 2. * floor)
    pose_response = .4 * response["object_position"] + .6 * response["object_rotation"]

    momentum = state.new_zeros(())
    if momentum_weight:
        rigid = _momentum_model(engine)
        model_momentum, physical_momentum = rigid.momenta(predicted), rigid.momenta(truth)
        model_momentum = model_momentum[..., 0, :] - model_momentum[..., 1, :]
        physical_momentum = physical_momentum[..., 0, :] - physical_momentum[..., 1, :]
        momentum = .5 * (
            _relative_vector_loss(model_momentum[..., :3], physical_momentum[..., :3], response_valid[..., 0], .0001)
            + _relative_vector_loss(model_momentum[..., 3:], physical_momentum[..., 3:],
                                    response_valid[..., 1], .000002)
        )
    loss = state_weight * state + keypoint_weight * keypoint + response_weight * pose_response + momentum_weight * momentum
    stats = dict(pair_state=state, pair_keypoint=keypoint, pair_pose_response=pose_response, pair_momentum_response=momentum,
                 pair_valid_branch_positions=valid.sum(), pair_supported_positions=response_valid.sum((0, 1)),
                 **{f"pair_state/{name}": _masked_mean(value, valid) for name, value in groups.items()})
    if aux is not None and "wrench" in data:
        measured_wrench = data["wrench"]
        valid_wrench = data["wrench_valid"].bool() & valid[..., None, None]
        measured_contact = data.get("contact")
        absolute, absolute_stats = wrench_loss(aux, measured_wrench, valid_wrench, contact=measured_contact)
        pair_valid_wrench = valid_wrench.all(2) & response_valid.any(-1)[..., None, None]
        model_wrench_delta = aux["wrench"][:, :, 0] - aux["wrench"][:, :, 1]
        actual_wrench_delta = measured_wrench[:, :, 0] - measured_wrench[:, :, 1]
        pair_valid_wrench &= torch.isfinite(actual_wrench_delta).all(-1)
        force, torque = _normalized_wrench_terms(model_wrench_delta, actual_wrench_delta, pair_valid_wrench, 1., .03)
        wrench_response = _bilateral_mean(force + torque, pair_valid_wrench)
        loss = loss + wrench_weight * absolute + wrench_response_weight * wrench_response
        stats.update(pair_wrench=absolute, pair_wrench_response=wrench_response,
                     **{f"pair/{name}": value for name, value in absolute_stats.items()})
    return loss, {key: value.detach() for key, value in stats.items()}
