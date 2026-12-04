"""Frozen, open-loop Cube1 dynamics evaluation and separately measured contact probes."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re
from types import SimpleNamespace

import torch
from torch import nn

from ...mdp import CONTROL_DT
from ..codec import DELTA_SLICES, STATE_SLICES
from ..contact_repair import open_scene
from ..contact_sampling import _digest
from ..qualification import PREDICTION_LIMITS, _prediction_errors, constant_velocity
from ..train import LIBRARY, TEACHER, module_hash
from .collection import BEHAVIORS, DISTRIBUTIONS, EVENTS, inside, split_ranges, write_json
from .dataset import HORIZONS, ReplayDataset, digest, read_json
from .world_model import build_model


SCHEMA = "dexgym.cube1.v1e3.qualification.v1"
SETTINGS = {
    "horizons": list(HORIZONS),
    "prediction_p95": {str(h): limits for h, limits in PREDICTION_LIMITS.items()},
    "primary_prediction_horizon": 4,
    "gradient": {"minimum_responses": 24, "direction_agreement": .8, "cosine_median": .7,
                 "required_groups": ["all", "left", "right"], "physical_repeat_multiplier": 5.},
    "r0_diagnostic": {"minimum_distinct_effective_cases": 24, "minimum_each_win_fraction": .55,
                      "positive_paired_median": True, "margin": "absolute center-repeat physical R0 difference"},
}
MODEL_ROOT = Path("models/bimanual_hoi_s0")
HISTORICAL = {
    "v1e": (MODEL_ROOT / "cube1_v1e_seed49_world_model.pt",
            Path("docs/bimanual_hoi_s0/v1e/evidence/seed49/four_step_64_seed49/model_wm.json")),
    "v1e1": (MODEL_ROOT / "cube1_v1e1_seed49_contact_wm.pt", None),
    "v1e2_a": (MODEL_ROOT / "v1e2/fit3000_a/wm_03000.pt", None),
    "v1e2_b750": (MODEL_ROOT / "v1e2/fit1500_b_focus/wm_00750.pt", None),
    "v1e2_c0": (MODEL_ROOT / "v1e2/fit3000_c0/wm_03000.pt", None),
    "v1e2_c1": (MODEL_ROOT / "v1e2/fit3000_c1/wm_03000.pt", None),
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _artifact(path):
    path = Path(path).resolve(strict=True)
    return {"path": str(path), "sha256": digest(path)}


def _verified(definition):
    path = Path(definition["path"])
    _require(digest(path) == definition["sha256"], f"Frozen bytes changed: {path}")
    return path


def _named(rows):
    for row in rows:
        name, separator, value = row.partition("=")
        _require(separator and value and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name),
                 "Use NAME=CHECKPOINT with a filename-safe name")
        yield name, value


def _contact_files(root, split, manifest):
    registration = read_json(root / "registration.json")
    receipt = read_json(root / "collection_report.json")
    lineage = _digest(manifest)
    _require(registration["split"] == receipt["split"] == split
             and registration["split_manifest_sha256"] == receipt["manifest_sha256"] == lineage,
             "Contact stress collection has the wrong source split or manifest")
    _require(receipt["matched_probe_cases"] > 0, "No actual matched physical probes")
    filenames = [root / "registration.json", root / "collection_report.json"]
    filenames += sorted(root.glob("branches-*.pt"))
    filenames += sorted(root.glob("acquisition-*-snapshot.pt"))
    if (root / "campaign_manifest.json").is_file():
        filenames.append(root / "campaign_manifest.json")
    _require(len(filenames) >= 4, "Missing archived branches or physical source snapshots")
    return [_artifact(path) for path in filenames]


def freeze(args):
    _require(args.count > 0 and args.usefulness_cases > 0, "Choose positive evaluation budgets")
    manifest = read_json(args.manifest)
    frozen_manifest = _artifact(args.manifest)
    replay = []
    for root in args.replay:
        info = root / "manifest.json"
        metadata = read_json(info)
        _require(metadata["status"] == "PASS" and metadata["split"] == args.split
                 and metadata["split_manifest_sha256"] == frozen_manifest["sha256"]
                 and metadata["reference_ranges"] == manifest["splits"][args.split]["reference_ranges"],
                 f"Replay is unsealed or belongs to another physical role: {root}")
        replay.append(_artifact(info))
    _require(len({row["path"] for row in replay}) == len(replay), "Duplicate replay release")
    candidates = {}
    for name, value in _named(args.candidate):
        _require(name not in candidates and name not in ("persistence", "constant_velocity"),
                 f"Duplicate or reserved predictor name: {name}")
        candidates[name] = _artifact(value)
    primary = args.primary or next(iter(candidates))
    _require(primary in candidates, "The frozen primary predictor must be an E.3 candidate")
    history = {} if args.no_default_historical else dict(HISTORICAL)
    for name, value in _named(args.historical):
        checkpoint, separator, receipt = value.partition("@")
        history[name] = (Path(checkpoint), Path(receipt) if separator else None)
    historical = {}
    for name, (checkpoint, receipt) in history.items():
        _require(name not in candidates and name not in ("persistence", "constant_velocity"),
                 f"Duplicate or reserved predictor name: {name}")
        receipt = receipt or checkpoint.with_suffix(".json")
        if checkpoint.is_file() and receipt.is_file():
            provenance = read_json(receipt)
            weights = _artifact(checkpoint)
            _require(weights["sha256"] == provenance["checkpoint_sha256"],
                     f"Historical checkpoint differs from its physical receipt: {name}")
            historical[name] = {"checkpoint": weights, "receipt": _artifact(receipt)}
        else:
            historical[name] = {"status": "UNAVAILABLE", "checkpoint_path": str(checkpoint),
                                "receipt_path": str(receipt)}
    contact = [] if args.contact_data is None else _contact_files(args.contact_data, args.split, manifest)
    registration = dict(schema=SCHEMA, split=args.split, protocol=SETTINGS, manifest=frozen_manifest,
                        replay=replay, candidates=candidates, primary=primary, historical=historical, contact=contact,
                        window_seed=args.seed, windows=args.count, usefulness_cases=args.usefulness_cases)
    args.registration.parent.mkdir(parents=True, exist_ok=True)
    with args.registration.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(registration, indent=2) + "\n")
    return registration


def _stats(values):
    finite = values[torch.isfinite(values)].double()
    result = dict(count=len(finite), nonfinite=len(values) - len(finite))
    if not len(finite):
        return result | dict(mean=None, rms=None, median=None, p90=None, p95=None, max=None)
    p50, p90, p95 = torch.quantile(finite, finite.new_tensor((.50, .90, .95))).tolist()
    return result | dict(mean=float(finite.mean()), rms=float(finite.square().mean().sqrt()),
                         median=p50, p90=p90, p95=p95, max=float(finite.max()))


def _pose_gate(stats, horizon):
    return all(stats[key]["count"] > 0 and stats[key]["nonfinite"] == 0 and stats[key]["p95"] <= limit
               for key, limit in PREDICTION_LIMITS[horizon].items())


def _hand_mode(fractions):
    sides = fractions.unflatten(-1, (2, 6)).gt(0).any(-1)
    return sides[..., 0].byte() | (sides[..., 1].byte() << 1)


def _cohorts(window, horizon):
    end = horizon - 1
    valid = window["mask"][:, end]
    first = window["current_contact_mode"][:, 0]
    known = window["current_contact_known"][:, 0]
    measured_mode = window["end_contact_mode"][:, :horizon]
    known_mode = window["contact_label_valid"][:, :horizon]
    changes = known & ((measured_mode != first[:, None]) & known_mode).any(-1)
    changes |= (((measured_mode[:, 1:] != measured_mode[:, :-1])
                 & known_mode[:, 1:] & known_mode[:, :-1]).any(-1))
    start = window["x"] if window["x"].ndim == 2 else window["x"][:, 0]
    linear = start[:, STATE_SLICES["object_linear_velocity"]].norm(dim=-1)
    angular = start[:, STATE_SLICES["object_angular_velocity"]].norm(dim=-1)
    moving = (linear >= .03) | (angular >= .4)
    cohorts = {"all": valid, "static_hold": valid & known & (first != 0) & ~moving, "dynamic": valid & moving,
               "dynamic_rotation": valid & (angular >= .4),
               "initial_mode_unknown": valid & ~known, "contact_switch": valid & changes,
               "stable_contact": valid & known & ~changes & known_mode.all(-1)}
    for index, name in enumerate(("none", "left", "right", "both")):
        cohorts[f"start_{name}"] = valid & known & (first == index)
        cohorts[f"end_{name}"] = valid & known_mode[:, -1] & (measured_mode[:, -1] == index)
    if "distribution" in window:
        cohorts.update({f"distribution/{name}": valid & (window["distribution"][:, 0] == index)
                        for index, name in enumerate(DISTRIBUTIONS)})
        cohorts.update({f"behavior/{name}": valid & (window["behavior"][:, 0] == index)
                        for index, name in enumerate(BEHAVIORS)})
    for index, name in enumerate(EVENTS):
        if "contact_events" in window:
            events = (window["contact_events"][:, :horizon].long() >> index) & 1
            cohorts[f"event/{name}"] = valid & (events.bool() & known_mode).any(-1)
    return cohorts


def _window_input(window):
    x = window["x"][:, 0] if window["x"].ndim == 3 else window["x"]
    aux = window["aux"][:, 0] if window["aux"].ndim == 3 else window["aux"]
    return x, aux, window["sim"]


@torch.no_grad()
def open_loop(model, window, *, batch_size):
    """Use measured start and issued tape only, including during all valid prefixes."""
    state, aux, sim = _window_input(window)
    results = []
    for begin in range(0, len(state), batch_size):
        rows = slice(begin, begin + batch_size)
        x, previous, context = state[rows], aux[rows], sim[rows]
        outputs = []
        for tick in range(window["u"].shape[1]):
            command = window["u"][rows, tick]
            hold = torch.cat((x[..., :40], previous), dim=-1)
            command = torch.where(window["mask"][rows, tick, None], command, hold)
            x = model(x, command, previous, context)
            previous = command[..., -24:]
            outputs.append(x)
        results.append(torch.stack(outputs, dim=1))
    return torch.cat(results)


@torch.no_grad()
def score_prediction(codec, window, predictions):
    """Preserve finite/nonfinite counts and historical max-per-frame keypoint semantics."""
    result = {}
    for horizon in HORIZONS:
        if horizon > window["x1"].shape[1]:
            break
        terminal = horizon - 1
        actual = window["x1"][:, terminal]
        valid = window["mask"][:, terminal]
        identity = window["episode_id"][:, terminal]
        groups = _cohorts(window, horizon)
        # Invalid rows may be padded after a physical reset; decode valid rows only.
        rows = valid.nonzero().flatten()
        truths = actual[rows]
        if len(rows):
            predicted = predictions[:, terminal][rows]
            finite = torch.isfinite(predicted).all(-1)
            safe = torch.where(finite[:, None], predicted, truths)
            errors = _prediction_errors(codec, safe, truths, codec.decode(truths))
            errors = {name: torch.where(finite, value, torch.nan) for name, value in errors.items()}
        else:
            # Historical error renderer requires nonempty batches for SO(3) reshape and FK.
            start = _window_input(window)[0][:1]
            errors = {name: value[:0] for name, value in
                      _prediction_errors(codec, start, start, codec.decode(start)).items()}
        by_group = {group: {name: _stats(values[selected[rows]]) for name, values in errors.items()}
                    for group, selected in groups.items()}
        result[str(horizon)] = dict(denominators={name: int(mask.sum()) for name, mask in groups.items()},
                                    source_episodes={name: len(identity[mask].unique()) for name, mask in groups.items()},
                                    predictors=by_group,
                                    pose_pass=_pose_gate(by_group["all"], horizon) if horizon in PREDICTION_LIMITS else None)
    return result


def _cpu(values):
    return {name: value.detach().cpu() for name, value in values.items()}


def _tape(window):
    start, aux, sim = _window_input(window)
    metadata = {name: tensor for name, tensor in window.items() if name not in ("x", "aux", "x1", "sim", "u")}
    return _cpu(metadata | dict(initial=start, initial_previous_wrist=aux, sim=sim,
                                issued=window["u"], measured=window["x1"]))


def _contact_window(data, sim, arms):
    from ..contact_qualification import _anchor_rows

    source_rows = _anchor_rows(data) if arms == (0,) else torch.arange(len(data["start"]), device=sim.device)
    members = torch.tensor(arms, dtype=torch.long, device=sim.device).repeat(len(source_rows))
    source_rows = source_rows.repeat_interleave(len(arms))
    state = data["state"][source_rows, :, members]
    commands = data["issued"][source_rows, :, members]
    flags = data["physical_flags"][source_rows, :, members]
    exact = data["solver_match"][source_rows, members]
    valid = flags[..., 0] & ~flags[..., 1:].any(-1) & exact[:, None]
    valid = valid & torch.isfinite(state).all(-1) & torch.isfinite(commands).all(-1)
    mask = valid.byte().cumprod(1).bool()
    initial = _hand_mode(data["initial_contact"][source_rows].flatten(1))
    modes = _hand_mode(data["contact"][source_rows, :, members])
    tick = torch.arange(state.shape[1], device=sim.device)
    return dict(x=data["start"][source_rows, members], x1=state, u=commands,
                aux=data["auxiliary"][source_rows, members], sim=sim.expand(len(commands), -1), mask=mask,
                episode_id=data["episode"][source_rows, None].expand_as(mask),
                cursor=data["start_frame"][source_rows, None] + tick, arm=members,
                source_case=source_rows, direction_id=data["direction_id"][source_rows],
                current_contact_mode=initial[:, None].expand_as(mask),
                current_contact_known=torch.ones_like(mask), contact_mode=modes, end_contact_mode=modes,
                contact_label_valid=mask, raw_action=data["raw"][source_rows, :, members], physical_flags=flags)
