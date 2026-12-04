"""Frozen V1-E.1 forecast and response tests for actual contact snapshots."""

import json
from pathlib import Path

import numpy as np
import torch

from ..mdp import ACTION_DIM, CONTROL_DT
from .codec import DELTA_SLICES, STATE_SLICES
from .contact_sampling import _digest
from .qualification import (
    AXIS_GROUPS, COSINE_MEDIAN, HORIZONS, MIN_RESPONSES, OBJECT_RESPONSE_FLOORS, PREDICTION_LIMITS,
    SIGN_AGREEMENT, _error_report, _gradient_ok, _model_action_response, _prediction_errors,
    _response_metrics, _response_significant, _world_rotation_tangent, constant_velocity,
)


PROTOCOL = {
    "primary_horizon": 4,
    "prediction_limits": PREDICTION_LIMITS,
    "direction_agreement": SIGN_AGREEMENT,
    "cosine_median": COSINE_MEDIAN,
    "min_strong_responses": MIN_RESPONSES,
    "individual_hand_pool": "unilateral finger, wrist translation and wrist rotation directions",
    "individual_hand_min_responses_per_object_channel": MIN_RESPONSES,
    "cluster_unit": "original physical acquisition episode",
    "bootstrap_draws": 400,
    "issued_center_max_abs_error": 2.e-5,
    "smooth_contact_rule": "four branch region signatures agree and loaded hands do not switch from the snapshot",
}


def _take_case(value, keys):
    for key in keys.split("."):
        value = value[key]
    return value


def load_contact_cases(directory, device, *, split, manifest, require_substeps=False):
    """Only immutable raw cross-lane branch records enter these tests."""
    commands = {
        "start": "initial.state",
        "auxiliary": "initial.auxiliary",
        "center_action": "center_action",
        "directions": "directions",
        "direction_id": "direction_id",
        "episode": "candidate.original_episode_id",
        "start_frame": "candidate.reference_cursor",
        "initial_contact": "candidate.contact_fraction",
        "issued": "trace.issued_command",
        "state": "trace.state",
        "contact": "trace.contact_fraction",
        "raw": "trace.raw_action",
        "valid": "scores.continuous_valid",
        "expected_hand": "scores.expected_hand",
        "actual_excited_hand": "scores.actual_excited_hand",
        "solver_match": "solver_match",
        "physical_flags": "trace.flags",
        "stable_controller": "scores.stable_controller",
        "stable_contact": "scores.unchanged_contact_regions",
    }
    if require_substeps:
        commands.update(wrench="trace.substep_hand_wrench_world", wrench_valid="trace.substep_wrench_valid",
                        wrench_mode="trace.substep_contact_mode")
    directory = Path(directory)
    registration = json.loads((directory / "registration.json").read_text(encoding="utf-8"))
    if registration["split"] != split or registration["split_manifest_sha256"] != _digest(manifest):
        raise ValueError("Registered physical-contact sample differs from the requested role or manifest")
    report = json.loads((directory / "collection_report.json").read_text(encoding="utf-8"))
    if report["split"] != split or report["manifest_sha256"] != _digest(manifest):
        raise ValueError("Contact collection receipt belongs to a different split")
    files = sorted(directory.glob("branches-*.pt"))
    if not files:
        raise ValueError(f"No completed contact branch packets in {directory}")
    chunks = {key: [] for key in commands}
    memory = {}
    for path in files:
        packet = torch.load(path, map_location="cpu", weights_only=True)
        for name, keys in commands.items():
            chunks[name].append(_take_case(packet, keys))
        for name, value in packet["initial"]["memory"].items():
            memory.setdefault(name, []).append(value[:, 0])
    data = {name: torch.cat(values).to(device) for name, values in chunks.items()}
    data["memory"] = {name: torch.cat(values).to(device) for name, values in memory.items()}
    phase = manifest["splits"][split]
    episodes = data["episode"] - phase["original_episode_id_start"]
    if len(episodes) != report["matched_probe_cases"]:
        raise ValueError("Physical-contact case count does not match the collection receipt")
    if not bool(((episodes >= registration["episode_offset"])
                 & (episodes < report["original_episode_end_offset"])).all()):
        raise ValueError("Physical-contact episodes fall outside their registered source file")
    within_ranges = torch.zeros_like(episodes, dtype=torch.bool)
    for begin, end in phase["reference_ranges"]:
        within_ranges |= (data["start_frame"] >= begin) & (data["start_frame"] + max(HORIZONS) < end)
    if not bool(within_ranges.all()):
        raise ValueError("Physical branches leave their registered reference split")
    directions = data["directions"]
    action_change = data["raw"][:, 0, 2] - data["raw"][:, 0, 3]
    data["epsilon"] = (action_change * directions).sum(-1) / (2 * directions.square().sum(-1))
    if not bool((torch.isfinite(data["epsilon"]) & (data["epsilon"] > 0.) & (data["epsilon"] <= .101)).all()):
        raise ValueError("Measured perturbation disagrees with the raw signed-action protocol")
    data["action_excited"] = ((data["expected_hand"] == data["actual_excited_hand"]).all(-1)
                              & data["expected_hand"].any(-1))
    center_flags = data["physical_flags"][:, :, 0]
    data["center_valid"] = (center_flags[..., 0] & ~center_flags[..., 1:].any(-1)).long().cumprod(1).bool()
    count = len(episodes)
    before = data["initial_contact"].reshape(count, 2, 6).gt(0).any(-1)
    centers = data["contact"][:, :, 0].reshape(count, max(HORIZONS), 2, 6).gt(0).any(-1)
    data["temporal_stable_contact"] = (centers == before[:, None]).all(-1).long().cumprod(1).bool()
    data["split"] = split
    return data


def _anchor_rows(data):
    """Keep at most one nominal trajectory per physical episode/cursor."""
    identities = zip(data["episode"].cpu().tolist(), data["start_frame"].cpu().tolist(), strict=True)
    first = {}
    for row, identity in enumerate(identities):
        first.setdefault(identity, row)
    return torch.as_tensor(list(first.values()), dtype=torch.long, device=data["start"].device)


@torch.no_grad()
def contact_prediction(engine, data, *, evidence=None):
    task = engine.task
    anchors = _anchor_rows(data)
    initial = current = data["start"][anchors, 0]
    auxiliary = data["auxiliary"][anchors, 0]
    sim = task.simulator_context[:1].expand(len(anchors), -1)
    states = data["state"][anchors, :, 0]
    commands = data["issued"][anchors, :, 0]
    loaded = data["contact"][anchors, :, 0].reshape(len(anchors), max(HORIZONS), 2, 6).gt(0).any(-1)
    initial_loaded = data["initial_contact"][anchors].reshape(len(anchors), 2, 6).gt(0).any(-1)
    linear = initial[:, STATE_SLICES["object_linear_velocity"]].norm(dim=-1)
    angular = initial[:, STATE_SLICES["object_angular_velocity"]].norm(dim=-1)
    static = (linear < .03) & (angular < .4)
    horizons, raw = {}, {}
    for tick in range(max(HORIZONS)):
        command = commands[:, tick]
        current, _ = engine.wm(current, command, task.dynamics(current, sim, auxiliary))
        auxiliary = task.replay_auxiliary(auxiliary, command)
        horizon = tick + 1
        if horizon not in HORIZONS:
            continue
        valid = data["valid"][anchors, tick]
        if "center_valid" in data:
            valid = data["center_valid"][anchors, tick]
        target = states[:, tick]
        measured = task.codec.decode(target)
        hands = initial_loaded.sum(-1)
        masks = {
            "all": torch.ones_like(valid), "static_hold": static & (hands > 0), "dynamic": ~static,
            "dynamic_rotation": angular >= .4, "initially_no_contact": hands == 0,
            "initially_left_only": initial_loaded[:, 0] & ~initial_loaded[:, 1],
            "initially_right_only": initial_loaded[:, 1] & ~initial_loaded[:, 0],
            "initially_both": hands == 2,
            "center_contact_switch": (loaded[:, :horizon] != initial_loaded[:, None]).flatten(1).any(-1),
        }
        alternatives = {
            "world_model": current, "persistence": initial,
            "constant_velocity": constant_velocity(task.codec, initial, horizon * CONTROL_DT),
        }
        result = {}
        for name, prediction in alternatives.items():
            errors = _prediction_errors(task.codec, prediction, target, measured)
            result[name] = {group: _error_report(errors, mask & valid) for group, mask in masks.items()}
        thresholds = PREDICTION_LIMITS[horizon]
        errors = result["world_model"]["all"]
        passed = all(errors[k]["nonfinite"] == 0 and errors[k]["p95"] is not None
                     and errors[k]["p95"] <= limit for k, limit in thresholds.items())
        horizons[str(horizon)] = {
            "pass": passed, "thresholds": thresholds, "predictors": result,
            "denominators": {key: int((mask & valid).sum()) for key, mask in masks.items()},
        }
        if evidence is not None:
            raw[str(horizon)] = {
                "states": {name: value.cpu() for name, value in (alternatives | {"measured": target}).items()},
                "groups": {name: (mask & valid).cpu() for name, mask in masks.items()},
            }
    if evidence is not None:
        torch.save({"episode": data["episode"][anchors].cpu(), "reference_cursor": data["start_frame"][anchors].cpu(),
                    "input": initial.cpu(), "commands": commands.cpu(), "horizons": raw}, evidence)
    return {"distinct_episode_cursor_pairs": int(len(anchors)),
            "distinct_episodes": int(data["episode"][anchors].unique().numel()), "horizons": horizons}


def _issued_action_response(engine, x, auxiliary, sim, commands, measured_command_tangent):
    task = engine.task

    def evaluate(issued):
        state, aux, results = x, auxiliary, []
        for tick in range(max(HORIZONS)):
            command = issued[:, tick]
            state, _ = engine.wm(state, command, task.dynamics(state, sim, aux))
            aux = task.replay_auxiliary(aux, command)
            if tick + 1 in HORIZONS:
                results.append(state)
        return torch.stack(results)

    prediction, tangent = torch.func.jvp(evaluate, (commands,), (measured_command_tangent,))
    rotation = STATE_SLICES["object_rotation"]
    return {
        "object_position": tangent[..., STATE_SLICES["object_position"]],
        "object_rotation": _world_rotation_tangent(prediction[..., rotation].unflatten(-1, (3, 3)),
                                                   tangent[..., rotation].unflatten(-1, (3, 3))),
    }


def _cluster_intervals(gradient, truth, strong, groups, *, seed=59301, draws=400):
    finite = strong & torch.isfinite(gradient).all(-1)
    if not bool(finite.any()):
        return {"source_episodes": 0, "agreement_ci95": None, "cosine_median_ci95": None}
    g, t = gradient[finite], truth[finite]
    axis = t.abs().argmax(-1, keepdim=True)
    agreement = (g.gather(-1, axis).sign() == t.gather(-1, axis).sign()).squeeze(-1).cpu().numpy()
    cosine = torch.nn.functional.cosine_similarity(g, t).cpu().numpy()
    groups = groups[finite].cpu().numpy()
    keys = np.unique(groups)
    if len(keys) < 2:
        return {"source_episodes": len(keys), "agreement_ci95": None, "cosine_median_ci95": None}
    clusters = [np.flatnonzero(groups == key) for key in keys]
    generator = np.random.default_rng(seed)
    estimates = []
    for draw in generator.integers(0, len(keys), size=(draws, len(keys))):
        selected = np.concatenate([clusters[index] for index in draw])
        estimates.append((agreement[selected].mean(), np.median(cosine[selected])))
    lo, hi = np.quantile(estimates, (.025, .975), axis=0).tolist()
    return {"source_episodes": len(keys), "agreement_ci95": [lo[0], hi[0]], "cosine_median_ci95": [lo[1], hi[1]]}


@torch.no_grad()
def contact_gradients(engine, data, *, batch_size=128, evidence=None):
    total = len(data["start"])
    choose = torch.arange(total, device=engine.device)
    model_parts, issued_parts, decoder_error = {}, {}, []
    for rows in choose.split(batch_size):
        memory = {name: value[rows] for name, value in data["memory"].items()}
        state = data["start"][rows, 0]
        aux = data["auxiliary"][rows, 0]
        base = data["center_action"][rows]
        directions = data["directions"][rows]
        center = data["issued"][rows, :, 0]
        sim = engine.task.simulator_context[:1].expand(len(rows), -1)
        eps = data["epsilon"][rows, None, None]
        tangents = (data["issued"][rows, :, 2] - data["issued"][rows, :, 3]) / (2 * eps)
        raw_response = _model_action_response(engine, state, memory, sim, base, directions, aux)
        issued_response = _issued_action_response(engine, state, aux, sim, center, tangents)
        decoded = engine.task.commands.encode(engine.task.decode(base, memory).issued)
        decoder_error.append((decoded - center[:, 0]).abs().amax(-1))
        for name in OBJECT_RESPONSE_FLOORS:
            model_parts.setdefault(name, []).append(raw_response[name].detach())
            issued_parts.setdefault(name, []).append(issued_response[name].detach())
    raw_model = {name: torch.cat(parts, dim=1) for name, parts in model_parts.items()}
    issued_model = {name: torch.cat(parts, dim=1) for name, parts in issued_parts.items()}
    code = engine.task.codec
    eps = data["epsilon"][:, None]
    direction_id = data["direction_id"]
    left = (direction_id < 20) | ((direction_id >= 40) & (direction_id < 43)) | (
        (direction_id >= 46) & (direction_id < 49))
    single = (direction_id >= 0) & (direction_id < ACTION_DIM)
    selections = dict(all=torch.ones_like(left), left=left & single, right=~left & single, multi=~single)
    for name, begin, end in AXIS_GROUPS:
        selections[name] = (direction_id >= begin) & (direction_id < end)
    decoder_error = torch.cat(decoder_error)
    parity = torch.isfinite(decoder_error) & (decoder_error <= PROTOCOL["issued_center_max_abs_error"])
    report, raw_rows = {}, {}
    for j, horizon in enumerate(HORIZONS):
        t = horizon - 1
        state = data["state"][:, t]
        true_delta = code.difference(state[:, 3], state[:, 2]) / (2 * eps)
        noise = code.difference(state[:, 0], state[:, 1])
        legal = (data["valid"][:, t] & data["stable_controller"][:, t] & data["stable_contact"][:, t]
                 & data["temporal_stable_contact"][:, t])
        eligible = legal & data["action_excited"] & parity & data["solver_match"].all(-1)
        outcomes, truth_group, strong_group, repeated = {}, {}, {}, {}
        for group, selected in selections.items():
            block = {}
            for name, floor in OBJECT_RESPONSE_FLOORS.items():
                truth = true_delta[:, DELTA_SLICES[name]]
                repeat = noise[:, DELTA_SLICES[name]]
                accepted = eligible & selected
                strong = accepted & _response_significant(eps * truth, repeat, floor)
                raw = _response_metrics(raw_model[name][j], truth, repeat, accepted, floor, eps)
                by_issued = _response_metrics(issued_model[name][j], truth, repeat, accepted, floor, eps)
                raw["status"] = "INSUFFICIENT_RESPONSE_COVERAGE" if raw["compared"] < MIN_RESPONSES else (
                    "PASS" if _gradient_ok(raw) else "FAIL")
                if group in ("all", "left", "right"):
                    raw["cluster_uncertainty"] = _cluster_intervals(raw_model[name][j], truth, strong, data["episode"])
                block[name] = raw
                block[name]["issued_command_tangent"] = by_issued
                if group == "all":
                    truth_group[name], strong_group[name], repeated[name] = truth, strong, repeat
            outcomes[group] = block
        passed = all(_gradient_ok(outcomes[group][channel]) for group in ("all", "left", "right")
                     for channel in OBJECT_RESPONSE_FLOORS)
        report[str(horizon)] = {"pass": passed, "attempted_cases": total, "eligible": int(eligible.sum()),
                               "valid_physics": int(data["valid"][:, t].sum()),
                               "temporal_loaded_hand_switch": int((data["valid"][:, t]
                                                                   & ~data["temporal_stable_contact"][:, t]).sum()),
                               "eligible_episodes": int(data["episode"][eligible].unique().numel()),
                               "rejected_command_parity": int((legal & ~parity).sum()), "groups": outcomes}
        raw_rows[str(horizon)] = {"eligible": eligible, "truth": truth_group, "strong": strong_group,
                                 "noise": repeated}
    if evidence is not None:
        def cpu(values):
            return {name: cpu(value) if isinstance(value, dict) else value.cpu() for name, value in values.items()}
        torch.save(cpu({"raw_action_jvp": raw_model, "issued_command_jvp": issued_model, "horizons": raw_rows,
                        "episode": data["episode"], "reference_cursor": data["start_frame"],
                        "direction_id": direction_id, "epsilon": data["epsilon"],
                        "initial_issued_abs_error": decoder_error}), evidence)
    return {"protocol": PROTOCOL, "horizons": report,
            "first_step_issued_command_parity": {"matched": int(parity.sum()), "total": total,
                                                "finite_max_abs_error": float(decoder_error[parity].max())
                                                if bool(parity.any()) else None}}
