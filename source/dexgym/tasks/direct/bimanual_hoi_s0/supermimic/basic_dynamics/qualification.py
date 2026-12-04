"""Frozen, open-loop Cube1 dynamics evaluation and separately measured contact probes."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter
import re
from types import SimpleNamespace

import torch
from torch import nn

from ...mdp import CONTROL_DT
from ..codec import DELTA_SLICES, STATE_DIM, STATE_SLICES
from ..contact_repair import open_scene
from ..contact_sampling import _digest
from ..qualification import PREDICTION_LIMITS, _prediction_errors, constant_velocity
from ..train import LIBRARY, TEACHER, module_hash
from .collection import BEHAVIORS, DISTRIBUTIONS, EVENTS, episode_prefix, inside, split_ranges, write_json
from .dataset import HORIZONS, ReplayDataset, digest, read_json
from .world_model import SIM_CONTEXT_DIM, WRIST_CONTEXT_DIM, build_model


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


def _contact_files(root, split, manifest, manifest_sha256):
    registration = read_json(root / "registration.json")
    receipt = read_json(root / "collection_report.json")
    lineage = _digest(manifest)
    _require(registration["split"] == receipt["split"] == split
             and registration["split_manifest_sha256"] == receipt["manifest_sha256"] == lineage,
             "Contact stress collection has the wrong source split or manifest")
    _require(receipt["matched_probe_cases"] > 0, "No actual matched physical probes")
    campaign_path = root / "campaign_manifest.json"
    campaign = read_json(campaign_path)
    _require(campaign["diagnostic_only"] is False and campaign["parameters"].get("operation") == "collect-contact"
             and campaign["split_manifest_sha256"] == manifest_sha256
             and campaign["scene_identity"]["reference_sha256"] == manifest["reference_sha256"]
             and campaign["actor_updates"] == campaign["critic_updates"] == 0,
             "Contact source is not a freshly acquired, frozen-policy E.3 physical campaign")
    branches = sorted(root.glob("branches-*.pt"))
    snapshots = sorted(root.glob("acquisition-*-snapshot.pt"))
    _require(bool(branches) and bool(snapshots), "Missing archived branches or physical source snapshots")
    filenames = [root / "registration.json", root / "collection_report.json", root / "directions.json",
                 campaign_path, *branches, *snapshots]
    return [_artifact(path) for path in filenames]


def _freeze_replays(roots, split, ranges, manifest_sha256):
    releases, prefixes = [], []
    for root in roots:
        info = root / "manifest.json"
        metadata = read_json(info)
        _require(metadata["status"] == "PASS" and metadata["split"] == split
                 and metadata["split_manifest_sha256"] == manifest_sha256 and metadata["reference_ranges"] == ranges,
                 f"Replay is unsealed or belongs to another physical role: {root}")
        prefix = episode_prefix(split, metadata["run_id"])
        _require(metadata["episode_prefix"] == prefix, f"Replay namespace does not match the declared run: {root}")
        releases.append(_artifact(info))
        prefixes.append(prefix)
    return releases, prefixes


def _check_replay_ancestry(ancestors, independent):
    hashes = {row["manifest_sha256"] for row in independent}
    prefixes = {row["episode_prefix"] for row in independent}
    _require(all(row["manifest_sha256"] not in hashes and row["episode_prefix"] not in prefixes
                 for row in ancestors), "Candidate ancestor used an independent evaluation release")


def freeze(args):
    _require(args.count > 0 and args.usefulness_cases > 0, "Choose positive evaluation budgets")
    manifest = read_json(args.manifest)
    frozen_manifest = _artifact(args.manifest)
    replay, prefixes = _freeze_replays(args.replay, args.split, manifest["splits"][args.split]["reference_ranges"],
                                       frozen_manifest["sha256"])
    cold_replay, cold_prefixes = _freeze_replays(
        args.cold_replay, args.split, manifest["splits"][args.split]["reference_ranges"], frozen_manifest["sha256"])
    namespaces = prefixes + cold_prefixes
    _require(len(set(namespaces)) == len(namespaces), "Continuous releases share a physical episode namespace")
    independent = [dict(manifest_sha256=row["sha256"], episode_prefix=prefix)
                   for row, prefix in zip(cold_replay, cold_prefixes, strict=True)]
    candidates = {}
    for name, value in _named(args.candidate):
        _require(name not in candidates and name not in ("persistence", "constant_velocity"),
                 f"Duplicate or reserved predictor name: {name}")
        path = Path(value)
        receipt = path.with_suffix(".json")
        weights = _artifact(path)
        metadata = read_json(receipt)
        _require(metadata["checkpoint_sha256"] == weights["sha256"],
                 f"Candidate checkpoint does not match its training receipt: {name}")
        if independent:
            identity = metadata["identity"]
            _check_replay_ancestry([*identity["train"], *identity["development"]], independent)
        candidates[name] = {"checkpoint": weights, "receipt": _artifact(receipt)}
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
    contact = [] if args.contact_data is None else _contact_files(
        args.contact_data, args.split, manifest, frozen_manifest["sha256"])
    registration = dict(schema=SCHEMA, split=args.split, protocol=SETTINGS, manifest=frozen_manifest,
                        replay=replay, cold_replay=cold_replay, candidates=candidates, primary=primary,
                        historical=historical, contact=contact,
                        window_seed=args.seed, windows=args.count, usefulness_cases=args.usefulness_cases)
    if contact:
        method = read_json(args.contact_data / "registration.json")
        if method.get("direction_schedule") == all_directions_diagnostic_schedule.__name__:
            registration["supplemental_directions"] = True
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
    regions = fractions.unflatten(-1, (2, 6)) if fractions.shape[-1] == 12 else fractions
    sides = regions.gt(0).any(-1)
    return sides[..., 0].byte() | (sides[..., 1].byte() << 1)


def _cohorts(window, horizon):
    end = horizon - 1
    valid = window["mask"][:, end]
    first = window["current_contact_mode"][:, 0]
    known = window["current_contact_known"][:, 0]
    endpoint = "end_contact_mode" in window
    measured_mode = window["end_contact_mode" if endpoint else "contact_mode"][:, :horizon]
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
               "stable_contact": valid & known & (first != 0) & ~changes & known_mode.all(-1)}
    for index, name in enumerate(("none", "left", "right", "both")):
        cohorts[f"start_{name}"] = valid & known & (first == index)
        time = "end" if endpoint else "last_interval"
        cohorts[f"{time}_{name}"] = valid & known_mode[:, -1] & (measured_mode[:, -1] == index)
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
            hold = torch.cat((x[..., STATE_SLICES["finger_q"]], previous), dim=-1)
            command = torch.where(window["mask"][rows, tick, None], command, hold)
            x = model(x, command, previous, context)
            previous = command[..., -WRIST_CONTEXT_DIM:]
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
                current_contact_known=torch.ones_like(mask), contact_mode=modes,
                contact_label_valid=mask, raw_action=data["raw"][source_rows, :, members], physical_flags=flags)


def _matched_effects(codec, data, predictions):
    from ..qualification import OBJECT_RESPONSE_FLOORS, _response_metrics

    # Open-loop model effect of the separately measured issued tapes. Contact
    # switching rows are finite interventions, never evidence of a local derivative.
    predicted = predictions.unflatten(0, (-1, 2))
    result = {}
    for horizon in (1, 2, 4, 8):
        tick = horizon - 1
        physical = data["state"][:, tick]
        valid = data["valid"][:, tick] & data["solver_match"].all(-1) & data["action_excited"]
        switch = ~data["stable_contact"][:, tick] | ~data["temporal_stable_contact"][:, tick]
        noise = codec.difference(physical[:, 0], physical[:, 1])
        truth = .5 * codec.difference(physical[:, 3], physical[:, 2])
        estimate = .5 * codec.difference(predicted[:, 1, tick], predicted[:, 0, tick])
        initially = _hand_mode(data["initial_contact"].flatten(1))
        cohorts = {"all": valid, "smooth_contact": valid & ~switch, "contact_switch": valid & switch,
                   "switch_left": valid & switch & (initially == 1),
                   "switch_right": valid & switch & (initially == 2),
                   "switch_both": valid & switch & (initially == 3)}
        result[str(horizon)] = {
            name: dict(eligible=int(mask.sum()), distinct_source_episodes=len(data["episode"][mask].unique()),
                       channels={key: _response_metrics(estimate[:, part], truth[:, part], noise[:, part],
                                                        mask, floor, torch.ones_like(truth[:, :1]))
                                 for key, floor in OBJECT_RESPONSE_FLOORS.items()
                                 for part in (DELTA_SLICES[key],)})
            for name, mask in cohorts.items()
        }
    return result


def _combined_direction_gradients(path, descriptions):
    from ..qualification import OBJECT_RESPONSE_FLOORS, _response_metrics

    archived = torch.load(path, map_location="cpu", weights_only=True)
    groups = {description["name"]: archived["direction_id"] == index
              for index, description in enumerate(descriptions) if description["group"] == "multi_axis"}
    for group, names in {
        "multi_finger": ("left_multi_finger", "right_multi_finger"),
        "combined_single_wrist": ("left_wrist_se3", "right_wrist_se3"),
        "bilateral_coupled": ("opposing_wrist_translation", "opposing_wrist_rotation",
                              "coupled_fingers", "finger_wrist_cross_hand"),
    }.items():
        groups[group] = torch.stack([groups[name] for name in names]).any(0)
    output = {}
    for index, (horizon, witness) in enumerate(archived["horizons"].items()):
        output[horizon] = {}
        for group, mask in groups.items():
            selected = witness["eligible"] & mask
            group_report = output[horizon][group] = {}
            for channel, floor in OBJECT_RESPONSE_FLOORS.items():
                model = archived["raw_action_jvp"][channel][index]
                strong = witness["strong"][channel] & selected & torch.isfinite(model).all(-1)
                values = _response_metrics(model, witness["truth"][channel], witness["noise"][channel],
                                           selected, floor, archived["epsilon"][:, None])
                values["distinct_measured_source_episodes"] = len(archived["episode"][strong].unique())
                group_report[channel] = values
    return output


def all_directions_diagnostic_schedule(groups, vectors, capacity):
    """Cycle through all fixed axes and coupled directions across real source worlds."""
    ordered = sorted(groups, key=lambda group: -int(
        (group[2]["contact_fraction"] > 0).any(-1).all(-1).sum()))
    cursor = 0
    for group in ordered:
        rows = torch.arange(len(group[2]["source_world"]), device=vectors.device)
        for selected in rows.split(capacity):
            if len(selected):
                direction = (torch.arange(len(selected), device=vectors.device) + cursor) % len(vectors)
                cursor += len(selected)
                yield group, selected, direction


class _BasicRewardAdapter(nn.Module):
    """Bridge the state-only model to the inherited state-only R0 audit."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, state, issued, context):
        _, auxiliary, simulator = context.split((STATE_DIM, WRIST_CONTEXT_DIM, SIM_CONTEXT_DIM), dim=-1)
        following = self.model(state, issued, auxiliary, simulator)
        # CubeTask.reward supplies neutral imagination checks independently;
        # the old contact-logit argument is unused for Cube1 R0.
        return following, state.new_zeros((*state.shape[:-1], 12))


class _HistoricalPredictor(nn.Module):
    def __init__(self, model, dynamics):
        super().__init__()
        self.model, self.dynamics = model, dynamics

    def forward(self, state, issued, auxiliary, simulator):
        return self.model(state, issued, self.dynamics(state, simulator, auxiliary))[0]


def _load_basic(definition, model, runs, registration, device, *, cold_runs=()):
    metadata = read_json(_verified(definition["receipt"]))
    file = _verified(definition["checkpoint"])
    payload = torch.load(file, map_location="cpu", weights_only=True)
    config = payload["model_config"]
    fields = ("variant", "feature_mode", "control_error", "hidden", "d1_velocity", "input_std_floor")
    network = build_model(model, **{name: config[name] for name in fields})
    _require(config == network.export_config(), f"E.3 architecture differs from its exported contract: {file}")
    _require(metadata["checkpoint_sha256"] == definition["checkpoint"]["sha256"]
             and metadata["update"] == payload["update"] and metadata["identity"] == payload["identity"]
             and payload["update"] > 0, f"Candidate training receipt differs: {file}")
    _require(all(payload[name] == 0 for name in ("actor_updates", "critic_updates", "policy_updates")),
             "Candidate does not preserve the frozen-policy E.3 training contract")
    identity = payload["identity"]
    ancestors = [*identity["train"], *identity["development"]]
    _require(identity["train"] and identity["development"] and all(
        all(ancestor[key] == runs[0][key] for key in ("reference_sha256", "scene_sha256", "split_manifest_sha256"))
        for ancestor in ancestors), "Candidate and evaluator have different frozen physical source contracts")
    independent = runs if registration["split"] == "qualification" else cold_runs
    _check_replay_ancestry(ancestors, independent)
    network.load_state_dict(payload["model"], strict=True)
    _require(int(network.normalization_count) > 0, "Checkpoint has no fitted training normalizer")
    return network.eval().requires_grad_(False).to(device), dict(
        checkpoint_sha256=definition["checkpoint"]["sha256"], update=payload["update"], model=config,
        train_release_sha256=[row["manifest_sha256"] for row in identity["train"]],
        development_release_sha256=[row["manifest_sha256"] for row in identity["development"]])


def _old_payload(file):
    import numpy as np
    from numpy import ndarray

    # Historical Engine checkpoints store an unused NumPy MT19937 state.
    # Restrict its legacy serialized globals while reading the WM weights.
    reconstruct = np._core.multiarray._reconstruct if hasattr(np, "_core") else np.core.multiarray._reconstruct
    allowed = [(reconstruct, "numpy.core.multiarray._reconstruct"),
               (reconstruct, "numpy._core.multiarray._reconstruct"), ndarray, np.dtype, type(np.dtype("uint32"))]
    with torch.serialization.safe_globals(allowed):
        return torch.load(file, map_location="cpu", weights_only=True)


def _load_historical(definition, task, compiled, scene, context):
    from dexgym.algorithms.supermimic.dex_reference.networks import WorldModel
    from ..codec import HybridStateCodec
    from ..contact_geometry import CONTACT_DYNAMICS_DIM, CONTACT_GEOMETRY_MODE, ContactGeometryDynamics
    from ..physics_informed.model import PhysicsInformedWorldModel
    from ..physics_informed.rigid_body_dynamics import RigidBodyDynamics, RigidBodySpec
    from ..train import WM_CODECS

    record = read_json(_verified(definition["receipt"]))
    file = _verified(definition["checkpoint"])
    identity = record["identity"]
    fields = ("reference_sha256", "scene_sha256", "mesh_sha256", "teacher_sha256", "action",
              "control_substeps", "dynamics")
    reason = next((key for key in fields if key in identity and identity[key] != scene[key]), None)
    if reason or any(key not in identity for key in ("reference_sha256", "scene_sha256", "physics_context")):
        return None, {"status": "INCOMPARABLE", "reason": f"Historical source identity differs or is incomplete ({reason})"}
    expected = context.new_tensor(identity["physics_context"])
    if expected.shape != context.shape[-1:] or not torch.isclose(context, expected, rtol=1e-7, atol=1e-8).all():
        return None, {"status": "INCOMPARABLE", "reason": "Historical model does not support the measured simulator context"}
    kind = identity["learned_codec"]
    architecture = identity.get("architecture")
    if kind not in (*WM_CODECS, CONTACT_GEOMETRY_MODE) or architecture not in (None, "a", "b", "c0", "c1"):
        return None, {"status": "INCOMPARABLE", "reason": f"Unsupported archived model architecture/codec: {architecture}/{kind}"}
    use_geometry = kind == CONTACT_GEOMETRY_MODE or architecture in ("a", "b", "c0", "c1")
    codec = HybridStateCodec(task.codec.geometry) if use_geometry else WM_CODECS[kind](task.codec.geometry)
    dynamics = ContactGeometryDynamics(task.codec.geometry) if use_geometry else task.dynamics
    config = record["learner"]
    payload = _old_payload(file)
    _require(payload["task_id"] == task.task_id and payload["format_version"] == 1
             and record["checkpoint_sha256"] == definition["checkpoint"]["sha256"], "Historical checkpoint receipt differs")
    network = WorldModel(CONTACT_DYNAMICS_DIM if use_geometry else task.dynamics_dim,
                         task.contact_dim, codec, task.command_dim, task.error_floor.cpu(), config["wm_hidden"],
                         config["amp"], control_error_features=config.get("control_error_features", False),
                         predict_contact_depth=config.get("contact_depth_weight", 0) > 0)
    if architecture in ("b", "c0", "c1"):
        spec = RigidBodySpec.from_model(compiled)
        physics = None if architecture == "b" else RigidBodyDynamics(spec)
        network = PhysicsInformedWorldModel(network, architecture, identity["temporal_wrench_segments"], physics,
                                            spec.com_body, wrench_limits=(80., 4.), residual_limits=(.20, .005))
    network.load_state_dict(payload["modules"]["wm"], strict=True)
    _require(record.get("wm_sha256") is None or module_hash(network) == record["wm_sha256"],
             f"Historical model state has a different byte digest: {file}")
    return _HistoricalPredictor(network, dynamics).to(context.device).eval().requires_grad_(False), dict(
        status="COMPARED", checkpoint_sha256=definition["checkpoint"]["sha256"], codec=kind,
        architecture=architecture, historical_exposure="same reference clip, earlier physical episodes")


def _evaluation_task(args, asset, reference, starts):
    from ..config import make_physical_env
    from ..task_adapter import CubeTask

    physical = make_physical_env(asset.load_model(), reference, starts, num_envs=4, device=args.device,
                                 seed=7301)
    return CubeTask(physical)


def _nominal_actor(task, args, reference):
    from ..config import load_teacher, make_learner_config
    from ..task_adapter import ExactPPOActor

    teacher, _ = load_teacher(args.teacher, reference, args.device)
    actor = ExactPPOActor(teacher).to(task.device).eval()
    return actor, make_learner_config()


def _reward_diagnostic(engine, args, asset, reference, starts, manifest, root, output, registration):
    from ..config import make_physical_env
    from ..contact_usefulness import OUTPUTS, _gate, audit_contact_usefulness

    _require(engine.device.type == "cuda", "R0 physical restores require the qualified Warp backend")
    probe = make_physical_env(asset.load_model(), reference, starts, num_envs=40, device=args.device,
                             seed=registration["window_seed"] + 7681)
    report = audit_contact_usefulness(engine, probe, root, manifest, output=output,
                                      max_cases=registration["usefulness_cases"], seed=registration["window_seed"],
                                      horizon=4, split=registration["split"], current_policy_only=False,
                                      critic_diagnostic=False)
    rows = torch.load(output / OUTPUTS[1], map_location="cpu", weights_only=True)["rows"]
    cases = [case for packet in rows for case in packet["cases"]]
    hands = torch.tensor([case["loaded_hands"] for case in cases])
    explore = torch.tensor([case["structured_behavior"] for case in cases])
    center = torch.cat([row["raw_branches"]["center"]["contact_fraction"] for row in rows])
    initial = hands[:, 0].byte() | (hands[:, 1].byte() << 1)
    switch = (_hand_mode(center) != initial[:, None]).any(-1)
    valid = torch.cat([row["metrics"]["valid"] & row["metrics"]["repeat_valid"] for row in rows])
    groups = dict(all=torch.ones_like(valid), left=initial == 1, right=initial == 2, both=initial == 3,
                  teacher=~explore, structured=explore, contact_switch=switch, stable_mode=~switch)
    goals = ("ascent_advantage", "ascent_minus_descent", "ascent_minus_random")
    report["by_physical_source"] = {name: dict(attempted=int(mask.sum()), **_gate(rows, valid & mask, goals))
                                    for name, mask in groups.items()}
    report["gate_use"] = "diagnostic; excluded from the dynamics status"
    write_json(output / "r0_groups.json", report)
    return report


@torch.no_grad()
def _native_tape(args, asset, reference, starts, manifest, registration):
    from ..config import make_physical_env
    from ..replay import PhysicalReplayEnv
    from ..task_adapter import CubeTask

    ranges = manifest["splits"][registration["split"]]["reference_ranges"]
    source = torch.as_tensor(starts)
    for horizon in reversed(HORIZONS):
        allowed = source[inside(source, ranges, reserve=horizon)]
        if len(allowed):
            break
    _require(len(allowed), "Native test cannot fit even one control within a reset-qualified held-out RSI interval")
    n = min(len(allowed), args.native_worlds)
    physical = make_physical_env(asset.load_model(), reference, starts, num_envs=n, device="cpu",
                                 seed=registration["window_seed"] + 17)
    physical.starts = allowed
    wrapper = PhysicalReplayEnv(physical)
    task = CubeTask(physical)
    actor, _ = _nominal_actor(task, SimpleNamespace(teacher=args.teacher, device="cpu"), reference)
    order = torch.randperm(len(allowed), generator=torch.Generator().manual_seed(registration["window_seed"]))[:n]
    reset_frames = allowed[order]
    obs = physical.reset(frames=reset_frames)
    episode = torch.arange(n)
    active = torch.ones(n, dtype=torch.bool)
    rows = []
    for tick in range(horizon):
        x, _, aux = task.read()
        cursor = physical.progress.cursor
        obs, _, terminated, truncated, _ = wrapper.step(actor(obs))
        result = wrapper.transition
        measured = result["replay_fields"]
        parity = (result["u"] - result["c"]).abs().amax(-1) <= 2e-5
        valid = active & result["valid"] & parity & inside(cursor, ranges, reserve=1)
        rows.append(dict(x=x, x1=result["x1"], u=result["u"], aux=aux, mask=valid,
                         episode_id=episode, cursor=cursor, contact_mode=_hand_mode(result["contact"]),
                         current_contact_mode=torch.zeros_like(episode), current_contact_known=torch.zeros_like(valid),
                         contact_label_valid=valid, actual_physical_substeps=measured["physical_substeps"]))
        episode = episode + n * (terminated | truncated).long()
        active = valid & ~terminated & ~truncated
    window = {name: torch.stack([row[name] for row in rows], dim=1).to(args.device) for name in rows[0]}
    return window | {"sim": task.simulator_context.to(args.device)}


def _measure_predictor(name, predictor, codec, cohorts, output):
    output.mkdir(exist_ok=True)
    results, trajectories = {}, {}
    for cohort, window in cohorts.items():
        n = window["u"].shape[1]
        if name == "persistence":
            state, _, _ = _window_input(window)
            predictions = state[:, None].expand(-1, n, -1)
        elif name == "constant_velocity":
            state, _, _ = _window_input(window)
            predictions = torch.stack([constant_velocity(codec, state, step * CONTROL_DT)
                                       for step in range(1, n + 1)], dim=1)
        else:
            predictions = predictor(window)
        results[cohort] = score_prediction(codec, window, predictions)
        trajectories[cohort] = predictions
    torch.save(_cpu(trajectories), output / f"{name}.pt")
    return results, trajectories


def _check_continuous_run(run, split, ranges, scene, context, *, cold):
    metadata = run.meta
    path = run.root
    _require(metadata["reference_ranges"] == [list(pair) for pair in ranges]
             and all(metadata[key] == scene[key] for key in ("reference_sha256", "scene_sha256", "mesh_sha256",
                                                             "teacher_sha256")),
             f"Frozen replay differs from the reference or compiled scene: {path}")
    prefix = episode_prefix(split, metadata["run_id"])
    episode = run.data["episode_id"] - prefix
    _require(metadata["episode_prefix"] == prefix and ((episode >= 0) & (episode < 2**42)).all(),
             f"Replay contains an episode outside its physical namespace: {path}")
    _require(torch.isclose(run.sim, context, rtol=1e-7, atol=1e-8).all(),
             f"Replay simulator context differs from the compiled physical environment: {path}")
    if cold:
        valid = run.data["valid"]
        _require((run.data["distribution"][valid] == DISTRIBUTIONS.index("cold_start")).all(),
                 f"Cold replay contains a valid non-cold control: {path}")


def _select_continuous(releases, registration, scene, context, ranges, device, *, cold=False):
    split = registration["split"]
    dataset = ReplayDataset([_verified(row).parent for row in releases], split, "cpu")
    for run in dataset.runs:
        _require(run.meta["split_manifest_sha256"] == registration["manifest"]["sha256"],
                 "Frozen continuous release uses a different split registration")
        _check_continuous_run(run, split, ranges, scene, context, cold=cold)
    selected = dataset.fixed_windows(registration["windows"], max(HORIZONS), registration["window_seed"])
    mask = selected["mask"]
    _require(mask[:, 0].all() and inside(selected["cursor"][mask], ranges, reserve=1).all(),
             "A measured issued window crosses a frozen reference interval")
    adjacent = mask[:, 1:]
    _require(((selected["cursor"][:, 1:] - selected["cursor"][:, :-1])[adjacent] == 1).all()
             and ((selected["episode_id"][:, 1:] == selected["episode_id"][:, :-1])[adjacent]).all(),
             "A valid selected window re-enters a reset or skips a measured cursor")
    return {name: value.to(device) for name, value in selected.items()}, dataset.receipts


def evaluate(args):
    started = perf_counter()
    _require(args.batch_size > 0 and args.native_worlds >= 0, "Choose positive batch size and nonnegative Native worlds")
    registration = read_json(args.registration)
    _require(registration["schema"] == SCHEMA and registration["protocol"] == SETTINGS,
             "Qualification protocol differs from the frozen targets")
    args.output.mkdir(parents=True, exist_ok=False)
    asset, model, reference, starts = open_scene(args)
    manifest = read_json(_verified(registration["manifest"]))
    registered_split = registration["split"]
    ranges = split_ranges(manifest, reference.sha256, reference.num_states)
    task = _evaluation_task(args, asset, reference, starts)
    from ..contact_repair import identity as scene_identity
    from ..contact_qualification import contact_gradients, load_contact_cases

    scene = scene_identity(task, asset, reference)
    context = task.simulator_context[0].detach().cpu()
    selected, receipts = _select_continuous(registration["replay"], registration, scene, context,
                                           ranges[registered_split], args.device)
    contexts = selected["sim"]
    cohorts = {"continuous": selected}
    cohort_receipts = {"continuous": receipts}
    cold_receipts = []
    if registration.get("cold_replay"):
        cold, cold_receipts = _select_continuous(registration["cold_replay"], registration, scene, context,
                                                 ranges[registered_split], args.device, cold=True)
        prefixes = {row["episode_prefix"] for row in receipts}
        _require(all(row["episode_prefix"] not in prefixes for row in cold_receipts),
                 "Cold and ordinary releases share a physical episode namespace")
        cohorts["cold_continuous"] = cold
        cohort_receipts["cold_continuous"] = cold_receipts
    branch, contact_root = None, None
    if registration["contact"]:
        contact_paths = [_verified(row) for row in registration["contact"]]
        parents = {path.parent for path in contact_paths}
        _require(len(parents) == 1, "Contact files must be from one registered acquisition")
        contact_root = parents.pop()
        _require(_contact_files(contact_root, registered_split, manifest,
                                registration["manifest"]["sha256"]) == registration["contact"],
                 "Additional or altered files in the frozen contact cohort")
        contact_scene = read_json(contact_root / "campaign_manifest.json")["scene_identity"]
        _require(all(contact_scene[key] == scene[key] for key in
                     ("reference_sha256", "scene_sha256", "mesh_sha256", "physics_context", "teacher_sha256")),
                 "Contact and continuous qualification use different physical scene or reference bytes")
        branch = load_contact_cases(contact_root, args.device, split=registered_split, manifest=manifest)
        _require(not any(torch.isin(branch["episode"], window["episode_id"][:, 0]).any() for window in cohorts.values()),
                 "Continuous and contact stress acquisitions share episode identities")
        cohorts["contact_stress"] = _contact_window(branch, task.simulator_context[:1], (0,))
        cohorts["contact_perturbed"] = _contact_window(branch, task.simulator_context[:1], (2, 3))
    if args.native_worlds:
        cohorts["native_continuous"] = _native_tape(args, asset, reference, starts, manifest, registration)
    torch.save({name: _tape(window) for name, window in cohorts.items()}, args.output / "physical_tapes.pt")
    outcome = dict(schema=SCHEMA, split=registered_split, registration_sha256=digest(args.registration),
                   registration=registration, actor_updates=0, policy_updates=0, critic_updates=0, models={},
                   cohort_windows={name: len(window["mask"]) for name, window in cohorts.items()},
                   continuous_release_receipts=cohort_receipts,
                   source_episodes={name: len(window["episode_id"][:, 0].unique()) for name, window in cohorts.items()},
                   cohort_contact_labels={name: ("tenth-solve load mode" if "end_contact_mode" in window
                                                 else "measured load in any of the ten control substeps")
                                          for name, window in cohorts.items()},
                   episode_contract="Same Cube1 reference clip; distinct acquired held-out episodes and frozen intervals.",
                   primary=registration["primary"], gradients=None, r0_diagnostic=None)
    if "native_continuous" in cohorts:
        native = cohorts["native_continuous"]
        outcome["native"] = dict(backend="Native MuJoCo", attempted_controls=native["mask"].numel(),
                                 configured_controls_per_world=native["mask"].shape[1],
                                 total_measured_solver_steps=int(native["actual_physical_substeps"].sum()),
                                 gravity_vectors_m_s2=native["sim"][:, :3].unique(dim=0).tolist())
    predictions_dir = args.output / "predictions"
    for name in ("persistence", "constant_velocity"):
        results, trajectories = _measure_predictor(name, None, task.codec, cohorts, predictions_dir)
        outcome["models"][name] = dict(status="COMPARED", predictions=results)
        del trajectories
    for name, definition in registration["historical"].items():
        if definition.get("status") == "UNAVAILABLE":
            outcome["models"][name] = definition
            continue
        network, details = _load_historical(definition, task, model, scene, contexts)
        if network is not None:
            results, trajectories = _measure_predictor(
                name, lambda window: open_loop(network, window, batch_size=args.batch_size),
                task.codec, cohorts, predictions_dir)
            details["predictions"] = results
            del trajectories
        outcome["models"][name] = details
        del network
    for name, definition in registration["candidates"].items():
        network, details = _load_basic(definition, model, receipts + cold_receipts, registration, args.device,
                                       cold_runs=cold_receipts)
        fingerprint = module_hash(network)
        results, trajectories = _measure_predictor(
            name, lambda window: open_loop(network, window, batch_size=args.batch_size),
            task.codec, cohorts, predictions_dir)
        outcome["models"][name] = dict(details, status="COMPARED", predictions=results, wm_sha256=fingerprint)
        if branch is not None and (name == registration["primary"] or args.all_gradients):
            primary_candidate = name == registration["primary"]
            adapter = _BasicRewardAdapter(network)
            engine = SimpleNamespace(wm=adapter, task=task, device=task.device)
            evidence = args.output / ("physical_gradients.pt" if primary_candidate else
                                      f"physical_gradients_{name}.pt")
            gradients = contact_gradients(engine, branch, batch_size=args.batch_size, evidence=evidence)
            gradients["combined_direction_diagnostics"] = _combined_direction_gradients(
                evidence, read_json(contact_root / "directions.json"))
            outcome["models"][name]["gradients"] = gradients
            if primary_candidate:
                outcome["gradients"] = gradients
                outcome["finite_intervention"] = _matched_effects(
                    task.codec, branch, trajectories["contact_perturbed"])
            if primary_candidate and args.usefulness:
                engine.actor, engine.cfg = _nominal_actor(task, args, reference)
                engine.critic = nn.Identity()
                policy_hash = module_hash(engine.actor)
                outcome["r0_diagnostic"] = _reward_diagnostic(
                    engine, args, asset, reference, starts, manifest, contact_root, args.output / "usefulness", registration)
                _require(module_hash(engine.actor) == policy_hash, "Frozen PPO Actor changed during qualification")
                outcome["frozen_r0_actor_sha256"] = policy_hash
        _require(module_hash(network) == fingerprint, "Evaluation modified a locked world model")
        del trajectories, network
    primary = outcome["models"][registration["primary"]]["predictions"]
    h4 = primary.get("contact_stress", {}).get("4")
    pose_pass = h4 is not None and h4["pose_pass"]
    response_pass = outcome["gradients"] is not None and outcome["gradients"]["horizons"]["4"]["pass"]
    outcome["gates"] = dict(primary_horizon=4, difficult_contact_pose=pose_pass,
                            smooth_left_right_and_pooled_action_gradient=response_pass,
                            continuous_pose_h4=primary["continuous"]["4"]["pose_pass"],
                            r0_diagnostic_only=True)
    outcome["status"] = ("SUPPLEMENTAL_DIRECTION_DIAGNOSTIC" if registration.get("supplemental_directions")
                         else "DEVELOPMENT" if registered_split != "qualification" else
                         "BLOCKED" if branch is None else "PASS" if pose_pass and response_pass else "FAIL")
    outcome["wall_seconds"] = perf_counter() - started
    output = args.output / "qualification.json"
    write_json(output, outcome)
    print(json.dumps(dict(status=outcome["status"], primary=outcome["primary"], gates=outcome["gates"],
                          cohorts=outcome["cohort_windows"], report=str(output))), flush=True)
    return outcome


def collect_contact(args):
    import mujoco
    import numpy as np
    from hashlib import sha256

    from ..config import make_physical_env
    from ..contact_repair import identity, record_run
    from ..contact_sampling import collect_contact_pairs

    _require(torch.device(args.device).type == "cuda", "Registered cross-lane contact probes require Warp")
    receipt = read_json(args.snapshot_receipt)
    _require(receipt["status"] == "PASS" and receipt["cross_lane_qualified_for_fixture"],
             "Requires passed Warp cross-lane snapshot and repeat-restore qualification")
    asset, model, reference, starts = open_scene(args)
    serialized = np.empty(mujoco.mj_sizeModel(model), dtype=np.uint8)
    mujoco.mj_saveModel(model, None, serialized)
    _require((receipt["reference_sha256"], receipt["teacher_sha256"], receipt["compiled_scene_sha256"], receipt["backend"])
             == (reference.sha256, digest(args.teacher), sha256(serialized).hexdigest(), "cuda"),
             "Snapshot repeat receipt belongs to a different compiled scene, teacher, or backend")
    manifest = read_json(args.manifest)
    split_ranges(manifest, reference.sha256, reference.num_states)
    task = _evaluation_task(args, asset, reference, starts)
    actor, _ = _nominal_actor(task, args, reference)
    before = module_hash(actor)
    engine = SimpleNamespace(task=task, actor=actor, device=task.device)
    probes = make_physical_env(asset.load_model(), reference, starts, num_envs=args.num_envs,
                              device=args.device, seed=args.seed)
    _require(not args.output.exists(), f"Output exists: {args.output}")
    direction_schedule = all_directions_diagnostic_schedule if args.all_directions_diagnostic else None
    _, measured = collect_contact_pairs(engine, probes, manifest, split=args.split, teacher=actor, output=args.output,
                                        budget=args.budget, episode_offset=args.episode_offset, seed=args.seed,
                                        direction_schedule=direction_schedule)
    _require(module_hash(actor) == before, "Frozen PPO Actor changed during contact acquisition")
    record_run(args.output, args, identity(task, asset, reference), diagnostic_only=False,
               source_actor_sha256=before, split_manifest_sha256=digest(args.manifest),
               snapshot_receipt_sha256=digest(args.snapshot_receipt), actor_updates=0, critic_updates=0,
               new_physical_controls=measured["attempted_controls"])
    print(json.dumps(measured), flush=True)


def _physical_arguments(parser):
    parser.add_argument("--library", type=Path, default=LIBRARY)
    parser.add_argument("--teacher", type=Path, default=TEACHER)
    parser.add_argument("--device", default="cuda:0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    register = commands.add_parser("freeze", help="Lock candidate weights, splits, physical source bytes and fixed draws")
    register.add_argument("--registration", type=Path, required=True)
    register.add_argument("--manifest", type=Path, required=True)
    register.add_argument("--replay", type=Path, action="append", required=True)
    register.add_argument("--cold-replay", type=Path, action="append", default=[],
                          help="bind separately acquired, exclusively cold-start replay to its own cohort")
    register.add_argument("--candidate", action="append", required=True, help="NAME=CHECKPOINT with adjacent training JSON")
    register.add_argument("--primary")
    register.add_argument("--historical", action="append", default=[], help="NAME=CHECKPOINT or NAME=CHECKPOINT@RECEIPT")
    register.add_argument("--no-default-historical", action="store_true")
    register.add_argument("--contact-data", type=Path)
    register.add_argument("--split", choices=("development", "qualification"), default="qualification")
    register.add_argument("--count", type=int, default=2048)
    register.add_argument("--seed", type=int, default=7301)
    register.add_argument("--usefulness-cases", type=int, default=64)
    assess = commands.add_parser("evaluate", help="Run immutable prediction and gradient comparison")
    assess.add_argument("--registration", type=Path, required=True)
    assess.add_argument("--output", type=Path, required=True)
    assess.add_argument("--batch-size", type=int, default=256)
    assess.add_argument("--all-gradients", action="store_true",
                        help="evaluate every new model on the same locked physical response tape")
    assess.add_argument("--usefulness", action="store_true", help="replay real 4-step R0 ascent/descent/random and repeats")
    assess.add_argument("--native-worlds", default=0, type=int, help="also collect this many independent CPU Native prediction tapes")
    _physical_arguments(assess)
    acquire = commands.add_parser("collect-contact", help="Acquire new registered Warp contact snapshots and matched branches")
    acquire.add_argument("--manifest", type=Path, required=True)
    acquire.add_argument("--output", type=Path, required=True)
    acquire.add_argument("--snapshot-receipt", type=Path, required=True)
    acquire.add_argument("--episode-offset", type=int, required=True)
    acquire.add_argument("--split", choices=("development", "qualification"), default="qualification")
    acquire.add_argument("--num-envs", type=int, default=48)
    acquire.add_argument("--budget", type=int, default=32000)
    acquire.add_argument("--seed", type=int, default=7301)
    acquire.add_argument("--all-directions-diagnostic", action="store_true")
    _physical_arguments(acquire)
    args = parser.parse_args()
    {"freeze": freeze, "evaluate": evaluate, "collect-contact": collect_contact}[args.operation](args)


if __name__ == "__main__":
    main()
