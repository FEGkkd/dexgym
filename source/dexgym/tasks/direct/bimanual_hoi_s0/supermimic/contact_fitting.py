"""Four-step repair updates on the historical Replay and new real contact branches."""

import torch

from .codec import DELTA_SLICES
from .contact_qualification import _anchor_rows
from .paired_dynamics import _response_loss
from .qualification import AXIS_GROUPS, OBJECT_RESPONSE_FLOORS, _response_significant


FIT_WINDOW = 4


def _center_loss(engine, data, rows):
    task = engine.task
    x, aux = data["start"][rows, 0], data["auxiliary"][rows, 0]
    sim = task.simulator_context[:1].expand(len(rows), -1)
    total = x.new_zeros(())
    positions = 0
    scale = torch.maximum(engine.wm.delta_norm.std(), engine.wm.error_floor)
    for tick in range(FIT_WINDOW):
        issued = data["issued"][rows, tick, 0]
        x, _ = engine.wm(x, issued, task.dynamics(x, sim, aux))
        aux = task.replay_auxiliary(aux, issued)
        measured = data["state"][rows, tick, 0]
        mask = data["center_valid"][rows, tick]
        error = task.codec.difference(x, measured)
        nominal, grouped = task.world_model_state_loss(error, scale)
        landmarks = task.world_model_pose_loss(x, measured)
        loss = (nominal + .18 * grouped["object_rotation"] + .07 * grouped["object_position"]
                + engine.cfg.kinematic_loss_weight * landmarks)
        total = total + torch.where(mask, loss, 0.).sum()
        positions = positions + mask.sum()
    return total / positions.clamp_min(1), positions


def pair_support(task, data):
    index = FIT_WINDOW - 1
    states = data["state"][:, index]
    endpoint_delta = task.codec.difference(states[:, 3], states[:, 2])
    noise = task.codec.difference(states[:, 0], states[:, 1])
    eligible = (data["solver_match"].all(-1) & data["action_excited"] & data["valid"][:, index]
                & data["stable_controller"][:, index] & data["stable_contact"][:, index]
                & data["temporal_stable_contact"][:, index]
                & torch.isfinite(endpoint_delta).all(-1) & torch.isfinite(noise).all(-1))
    supports = []
    for label, floor in OBJECT_RESPONSE_FLOORS.items():
        group = DELTA_SLICES[label]
        supports.append(eligible & _response_significant(.5 * endpoint_delta[:, group], noise[:, group], floor))
    return endpoint_delta, torch.stack(supports, -1)


def _pair_loss(engine, data, rows, endpoint_delta, support):
    task = engine.task
    x = data["start"][rows, 0].repeat_interleave(2, 0)
    aux = data["auxiliary"][rows, 0].repeat_interleave(2, 0)
    sim = task.simulator_context[:1].expand(len(x), -1)
    for tick in range(FIT_WINDOW):
        issued = data["issued"][rows, tick, 2:].flatten(0, 1)
        x, _ = engine.wm(x, issued, task.dynamics(x, sim, aux))
        aux = task.replay_auxiliary(aux, issued)
    solved = x.unflatten(0, (len(rows), 2))
    predicted = task.codec.difference(solved[:, 1], solved[:, 0])
    target = endpoint_delta[rows]
    position, rotation = support[rows].unbind(-1)
    position_floor = 2 * OBJECT_RESPONSE_FLOORS["object_position"]
    rotation_floor = 2 * OBJECT_RESPONSE_FLOORS["object_rotation"]
    return (
        .4 * _response_loss(predicted, target, position, "object_position", position_floor)
        + .6 * _response_loss(predicted, target, rotation, "object_rotation", rotation_floor)
        + .12 * _response_loss(predicted, target, rotation, "object_angular_velocity", rotation_floor / .02)
    )


def fit_contact_variant(engine, data, *, updates, pair_weight, seed, batch=128):
    if data["split"] != "train" or updates < 1 or batch < 3 or pair_weight < 0:
        raise ValueError("Positive training budgets and exclusively registered train data are required")
    generator = torch.Generator(device=engine.device).manual_seed(seed)
    anchor_rows = _anchor_rows(data)
    centers = anchor_rows[data["center_valid"][anchor_rows, FIT_WINDOW - 1]]
    if not len(centers):
        raise ValueError("No complete measured four-step nominal windows for repair")
    endpoint_delta, support = pair_support(engine.task, data)
    supported = support.any(-1)
    unilateral = data["expected_hand"].sum(-1) == 1
    pools = (
        (supported & unilateral & data["expected_hand"][:, 0]).nonzero().flatten(),
        (supported & unilateral & data["expected_hand"][:, 1]).nonzero().flatten(),
        (supported & ~unilateral).nonzero().flatten(),
    )
    active = [pool for pool in pools if len(pool)]
    if pair_weight and not active:
        raise ValueError("No trustworthy measured responses for the balanced variant")
    start = engine.profile_time()
    ordinary_positions, nominal_positions, paired_draws, metrics = 0, 0, 0, []

    def draw(pool, count):
        return pool[torch.randint(len(pool), (count,), device=engine.device, generator=generator)]

    for step in range(updates):
        ordinary = engine.fit_world_model()
        rows = draw(centers, batch)
        nominal, positions = _center_loss(engine, data, rows)
        pairs = nominal.new_zeros(())
        if pair_weight:
            per_group = batch // len(active)
            selection = torch.cat([draw(pool, per_group) for pool in active])
            pairs = _pair_loss(engine, data, selection, endpoint_delta, support)
            paired_draws += len(selection)
        engine.optimize("wm", nominal + pair_weight * pairs)
        ordinary_positions += int(ordinary["wm_state_positions"])
        nominal_positions += int(positions)
        if (step + 1) % 20 == 0 or step + 1 == updates:
            metrics.append({"ordinary_update": step + 1, "ordinary_loss": float(ordinary["wm_loss"]),
                            "contact_nominal_loss": float(nominal.detach()), "paired_loss": float(pairs.detach()),
                            "ordinary_positions": ordinary_positions, "contact_nominal_positions": nominal_positions,
                            "paired_draws": paired_draws})
    return {"ordinary_updates": updates, "contact_updates": updates, "contact_nominal_distinct": len(centers),
            "ordinary_wm_positions": ordinary_positions, "nominal_contact_positions": nominal_positions,
            "paired_unique_train_rows": int(supported.sum()), "paired_draws": paired_draws,
            "paired_unique_left_right_multi": [len(pool) for pool in pools], "pair_weight": pair_weight,
            "seconds": engine.profile_time() - start, "metrics": metrics,
            "axes": [entry[0] for entry in AXIS_GROUPS]}
