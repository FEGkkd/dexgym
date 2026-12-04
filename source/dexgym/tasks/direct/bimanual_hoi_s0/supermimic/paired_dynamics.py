"""Fit local action responses from disjoint, measured Warp perturbation pairs."""

import json
import math

import torch

from ..mdp import CONTROL_DT
from .codec import DELTA_SLICES
from .qualification import (
    HORIZONS, OBJECT_RESPONSE_FLOORS, _directions, _physical_derivative, _physical_pairs,
    _response_significant, legal_probe_frames,
)


def _training_frames(physical, excluded, anchors, seed, prefix_steps):
    possible = legal_probe_frames(physical, prefix_steps=prefix_steps).sort().values
    if len(excluded):
        # Keep complete probe windows separated from registered evaluation windows.
        possible = possible[((possible[:, None] - excluded).abs() > prefix_steps + max(HORIZONS)).all(-1)]
    if not 1 <= anchors <= len(possible):
        raise ValueError(f"Requested {anchors} separated training anchors, with {len(possible)} legal candidates")
    generator = torch.Generator(device=physical.device).manual_seed(seed)
    slot = torch.arange(anchors, device=physical.device)
    low = slot * len(possible) // anchors
    high = (slot + 1) * len(possible) // anchors
    offset = (torch.rand(anchors, device=physical.device, generator=generator) * (high - low)).long()
    return possible[low + offset]


def _collect_protocol(engine, physical, frames, directions, epsilon, prefix_steps):
    cases = frames.repeat(len(directions))
    actions = directions.repeat_interleave(len(frames), dim=0)
    per_batch = physical.num_envs // 4
    packets = []
    mask_counts = {}
    pulse_counts = {}
    physical_count = torch.zeros((), dtype=torch.long, device=physical.device)
    substep_count = torch.zeros_like(physical_count)
    for reference_frames, direction in zip(cases.split(per_batch), actions.split(per_batch), strict=True):
        packet = _physical_pairs(engine, physical, reference_frames, direction, epsilon, prefix_steps=prefix_steps)
        state, _, auxiliary, _, measured, valid, commands, substeps, full, _, prefix = packet
        physical_count += full
        substep_count += substeps
        if prefix is not None:
            physical_count += prefix["completed_physical_intervals"]
            substep_count += prefix["physical_solver_substeps"]
            for flag in ("before_pulse_valid", "pulse_state_match", "pulse_controller_match", "pulse_solver_match"):
                pulse_counts[flag] = pulse_counts.get(flag, 0) + prefix[flag].sum()
            hands = prefix["pulse_contact_hands"].long()
            contacts = torch.bincount(hands[:, 0] + 2 * hands[:, 1], minlength=4)
            pulse_counts["contact_cases_none_left_right_both"] = (
                pulse_counts.get("contact_cases_none_left_right_both", 0) + contacts
            )
        derivative, noise = _physical_derivative(engine.task.codec, measured, epsilon)
        finite = torch.isfinite(derivative).all(-1) & torch.isfinite(noise).all(-1)
        signal = finite[..., None] & torch.stack([
            _response_significant(epsilon * derivative[..., DELTA_SLICES[name]],
                                  noise[..., DELTA_SLICES[name]], floor)
            for name, floor in OBJECT_RESPONSE_FLOORS.items()
        ], -1)
        supported = []
        for index, horizon in enumerate(HORIZONS):
            flags = valid[horizon]
            physical_valid = flags["valid"]
            issued = physical_valid & flags["excited"]
            same_controller = issued & flags["controller_modes"]
            eligible = same_controller & flags["contact_modes"]
            keep = eligible[:, None] & signal[index]
            supported.append(keep)
            counts = dict(valid=physical_valid.sum(), issued_excited=issued.sum(),
                          issued_excited_same_controller=same_controller.sum(), eligible=eligible.sum(),
                          valid_measured_signal=(physical_valid[:, None] & signal[index]).sum(0),
                          excited_measured_signal=(issued[:, None] & signal[index]).sum(0),
                          retained_measured_signal=keep.sum(0))
            totals = mask_counts.setdefault(str(horizon), {})
            for name, value in counts.items():
                totals[name] = totals.get(name, 0) + value
        # Preserve the actual signed response in physical units. The
        # denominator 2ε is used for diagnosis only.
        finite_change = (2. * epsilon * derivative).transpose(0, 1)
        support = torch.stack(supported, 1)
        packets.append((state, auxiliary, commands[:, :, 2:].transpose(0, 1), finite_change, support))
    candidate_data = tuple(torch.cat(columns) for columns in zip(*packets, strict=True))
    supported = candidate_data[-1]
    selected = supported.any((1, 2))
    metrics = dict(prefix_steps=prefix_steps, planned_cases=len(cases),
                   attempted_physical_transitions=(
                       math.ceil(len(cases) / per_batch) * physical.num_envs * (prefix_steps + max(HORIZONS))
                   ),
                   training_physical_transitions=int(physical_count), physical_solver_substeps=int(substep_count),
                   selected_cases=int(selected.sum()),
                   eligibility_by_horizon={
                       horizon: {name: value.tolist() for name, value in flags.items()}
                       for horizon, flags in mask_counts.items()
                   },
                   pulse_counts={name: count.tolist() for name, count in pulse_counts.items()},
                   support_by_direction_horizon_channel=(
                       supported.unflatten(0, (len(directions), len(frames))).sum(1).tolist()
                   ))
    return tuple(values[selected] for values in candidate_data), metrics


@torch.no_grad()
def collect_pairs(engine, physical, *, excluded_frames, anchors, seed, epsilon=.08, prefix_steps=6):
    if physical is engine.task.physical:
        raise ValueError("Paired training requires a separate cohort from main replay collection")
    if physical.device != engine.device or physical.num_envs < 4 or not 0. < epsilon <= .1:
        raise ValueError("Need four matched solver lanes and an in-bound central probe")
    if physical.reference.sha256 != engine.task.physical.reference.sha256:
        raise ValueError("Paired training and model reference differ")
    excluded = torch.as_tensor(excluded_frames, dtype=torch.long, device=physical.device).flatten().unique()
    frames = _training_frames(physical, excluded, anchors, seed, prefix_steps)
    directions, names = _directions(physical.device)
    # Run both schedules on the predeclared training-only intervals. Bare
    # starts retain dynamics outside the warmed contact distribution.
    protocols = (prefix_steps, 0) if prefix_steps else (0,)
    data, reports = zip(*(_collect_protocol(engine, physical, frames, directions, epsilon, prefix)
                          for prefix in protocols), strict=True)
    dataset = tuple(torch.cat(columns) for columns in zip(*data, strict=True))
    supported = dataset[-1]
    report = dict(
        status="TRAINING_DATA_READY" if len(supported) else "NO_MEASURED_RESPONSE",
        used_for_qualification=False,
        seed=seed, warm_prefix_steps=prefix_steps, epsilon_raw=epsilon,
        training_frames=frames.tolist(), excluded_evaluation_frames=excluded.tolist(),
        separated_candidate_windows=True, exact_prefix_state_controller_solver_match=True,
        matched_cases=sum(r["planned_cases"] for r in reports), supervised_unique_pairs=len(supported),
        strong_cases_by_horizon_and_channel=supported.sum(0).tolist(),
        horizon_order=HORIZONS, channel_order=["position", "rotation"], directions=names,
        half_displacement_floors=OBJECT_RESPONSE_FLOORS, repeat_noise_multiplier=5,
        protocols=reports,
        attempted_physical_transitions=sum(r["attempted_physical_transitions"] for r in reports),
        training_physical_transitions=sum(r["training_physical_transitions"] for r in reports),
        physical_solver_substeps=sum(r["physical_solver_substeps"] for r in reports),
    )
    report_path = engine.log_dir / "paired_collection.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not len(supported):
        raise RuntimeError(f"No eligible Warp pairs with measured object response. Diagnostics in {report_path}")
    return dataset, report


def _response_loss(prediction, target, valid, group, scale_floor):
    group = DELTA_SLICES[group]
    target = target[..., group]
    residual = prediction[..., group] - target
    residual = torch.where(valid[..., None] > 0, residual, torch.zeros_like(residual))
    target = torch.where(valid[..., None] > 0, target, torch.zeros_like(target))
    magnitude = target.square().sum(-1).clamp_min(scale_floor ** 2)
    return ((residual.square().sum(-1) / magnitude) * valid).sum() / valid.sum().clamp_min(1)


def fit_pairs(engine, data, *, batches, batch_size, weight, rotation_weight=.5,
              angular_response_weight=0., replay_period=4, horizon_weights=None):
    x0, initial_context, commands, truth, strong = data
    if not len(x0) or batches < 1 or batch_size < 1:
        raise ValueError("Paired fitting requires measured pairs and a positive minibatch budget")
    if (not 0. <= rotation_weight <= 1. or not math.isfinite(angular_response_weight)
            or angular_response_weight < 0. or replay_period < 1):
        raise ValueError("Paired fitting requires valid response weights and a positive replay period")
    if horizon_weights is not None:
        if (len(horizon_weights) != len(HORIZONS)
                or any(not math.isfinite(value) or value < 0 for value in horizon_weights)
                or not sum(horizon_weights)):
            raise ValueError("Paired horizon weights must be non-negative and include a positive value")
        weights_tensor = x0.new_tensor(horizon_weights)
    device = x0.device
    task = engine.task
    updates = []
    replay_positions = 0
    replay_updates = 0
    position_floor = 2. * OBJECT_RESPONSE_FLOORS["object_position"]
    rotation_floor = 2. * OBJECT_RESPONSE_FLOORS["object_rotation"]
    # The smallest resolved one-tick rotation corresponds to this difference
    # in angular velocity. It bounds the cost of near-zero endpoint changes.
    angular_floor = rotation_floor / CONTROL_DT
    weights = dict(object_position=1. - rotation_weight, object_rotation=rotation_weight,
                   object_angular_velocity=angular_response_weight)
    started = engine.profile_time()
    for update in range(batches):
        ids = torch.randint(len(x0), (batch_size,), device=device)
        x = x0[ids].repeat_interleave(2, 0)
        auxiliary = initial_context[ids].repeat_interleave(2, 0)
        sim = task.simulator_context[:1].expand(len(x), -1)
        predictions = []
        for step in range(max(HORIZONS)):
            u = commands[ids, step].flatten(0, 1)
            x, _ = engine.step_wm(x, u, task.dynamics(x, sim, auxiliary))
            auxiliary = task.replay_auxiliary(auxiliary, u)
            if step + 1 in HORIZONS:
                states = x.unflatten(0, (len(ids), 2))
                predictions.append(task.codec.difference(states[:, 1], states[:, 0]))
        prediction = torch.stack(predictions, 1)
        target = truth[ids]
        position_support, rotation_support = strong[ids].unbind(-1)
        if horizon_weights is not None:
            position_support = position_support * weights_tensor
            rotation_support = rotation_support * weights_tensor
        position = _response_loss(prediction, target, position_support, "object_position", position_floor)
        rotation = _response_loss(prediction, target, rotation_support, "object_rotation", rotation_floor)
        angular = prediction.new_zeros(())
        if angular_response_weight:
            # Both endpoints use measured world-frame angular velocity from
            # the same plus/minus lanes that support the orientation response.
            angular = _response_loss(prediction, target, rotation_support, "object_angular_velocity", angular_floor)
        loss = ((1. - rotation_weight) * position + rotation_weight * rotation
                + angular_response_weight * angular)
        engine.optimize("wm", weight * loss)
        updates.append(torch.stack((loss, position, rotation, angular)).detach())
        if (update + 1) % replay_period == 0:
            replay_positions += int(engine.fit_world_model()["wm_state_positions"])
            replay_updates += 1
    combined, *components = torch.stack(updates, 1).tolist()
    summary = min(20, len(combined))
    return dict(paired_fit_updates=batches, paired_fit_samples=batch_size * batches,
                paired_fit_loss_weight=weight, paired_response_weights=weights,
                paired_horizon_weights=horizon_weights,
                paired_angular_response_floor_rad_s=angular_floor, paired_replay_period=replay_period,
                paired_fit_support_by_horizon_and_channel=strong.sum(0).tolist(),
                interleaved_replay_updates=replay_updates, interleaved_replay_samples=replay_positions,
                paired_fit_seconds=engine.profile_time() - started,
                first_loss=sum(combined[:summary]) / summary,
                last_loss=sum(combined[-summary:]) / summary,
                paired_fit_curve=combined,
                paired_fit_component_curves=dict(zip(weights, components, strict=True)))
