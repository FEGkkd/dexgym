"""Measure E.4 contact-conditioned prediction and paired responses on locked physical tapes."""

import argparse
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path

import numpy as np
import torch

from .visualize import rotation_error_deg


HORIZONS = (1, 2, 4, 8)
ROLES = ("historical", "same_stage", "unseen_stage", "development")
POSE_LIMITS = {1: (2., 2., 2.), 4: (5., 5., 4.), 8: (10., 10., 8.)}
POSE_CHANNELS = ("object_position_mm", "object_rotation_deg", "keypoint_mm")
RESPONSE_FLOORS = {"position_mm": .05, "rotation_deg": .05, "angular_velocity_rad_s": .05}
DEFAULT_MODELS = dict(zip(("D0-14k", "D0-40k", "E4-A", "E4-B", "E4-C", "E4-D"),
                         ("d0_14k", "d0_40k", "e4a", "e4b", "e4c", "e4d"), strict=True))


def digest(path):
    with Path(path).open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def _numpy(value):
    return value.numpy() if torch.is_tensor(value) else np.asarray(value)


def _np_dict(mapping):
    return {key: _numpy(value) for key, value in mapping.items()}


def _clip_indices(mask, tape):
    ids = np.flatnonzero(mask)
    if not len(ids):
        return ids
    episode = tape["episode_id"][:, 0]
    run = tape.get("run_id", np.zeros_like(episode))
    cursor = tape["cursor"][:, 0]
    identity = np.column_stack((run[ids], episode[ids], cursor[ids]))
    _, indices = np.unique(identity, axis=0, return_index=True)
    return ids[np.sort(indices)]


def _episodes(tape, ids):
    return np.unique(np.column_stack((tape.get("run_id", np.zeros(len(tape["episode_id"])))[ids],
                                     tape["episode_id"][ids, 0])), axis=0, return_inverse=True)[1]


def _summary(value, statistic=.95):
    value = np.asarray(value, dtype=np.float64)
    points = value[np.isfinite(value)]
    return dict(finite=int(len(points)), nonfinite=int(len(value) - len(points)),
                mean=float(points.mean()) if len(points) else None,
                median=float(np.median(points)) if len(points) else None,
                p95=float(np.quantile(points, statistic)) if len(points) else None)


def _seed(seed, *tags):
    return int.from_bytes(sha256(repr((seed, *tags)).encode()).digest()[:8], "little")


def _weighted_quantiles(values, chains, sampled_counts, quantile):
    idx = np.argsort(values, kind="stable")
    ordered = values[idx]
    cum = sampled_counts[:, chains[idx]].cumsum(axis=1)
    position = (cum[:, -1] - 1) * quantile
    low = np.floor(position)
    lo = (cum <= low[:, None]).sum(axis=1)
    hi = (cum <= np.ceil(position)[:, None]).sum(axis=1)
    return ordered[lo] + (position - low) * (ordered[hi] - ordered[lo])


def episode_interval(measure, episode, *, draws, seed, statistic=.95, baseline=None):
    """Paired episode bootstrap, including all matched windows of a sampled episode."""
    observed = np.asarray(measure, dtype=np.float64)
    finite = np.isfinite(observed)
    if baseline is not None:
        baseline = np.asarray(baseline, dtype=np.float64)
        finite &= np.isfinite(baseline)
        baseline = baseline[finite]
    observed = observed[finite]
    unique, chains = np.unique(np.asarray(episode)[finite], return_inverse=True)
    result = dict(paired_windows=int(len(observed)), distinct_physical_episodes=int(len(unique)), bootstrap_draws=draws,
                  statistic="mean" if statistic is None else f"p{round(statistic * 100)}",
                  candidate_minus_baseline=baseline is not None, estimate=None, ci95=None)
    if not len(observed):
        return result
    func = np.mean if statistic is None else lambda x: np.quantile(x, statistic)
    result["estimate"] = float(func(observed) - (func(baseline) if baseline is not None else 0.))
    if len(unique) < 2 or draws == 0:
        return result
    rng = np.random.default_rng(seed)
    bands = []
    for offset in range(0, draws, 32):
        count = rng.multinomial(len(unique), np.full(len(unique), 1. / len(unique)), size=min(32, draws - offset))
        if statistic is None:
            weights = count[:, chains]
            delta = observed if baseline is None else observed - baseline
            bands.extend((weights @ delta / weights.sum(1)).tolist())
        else:
            summary = _weighted_quantiles(observed, chains, count, statistic)
            if baseline is not None:
                summary -= _weighted_quantiles(baseline, chains, count, statistic)
            bands.extend(summary.tolist())
    result["ci95"] = np.quantile(bands, (.025, .975)).tolist()
    return result


def sorted_sources(tape, horizon):
    """Check the frozen per-row physical suffix before deriving contact categories."""
    mask = tape["mask"]
    if mask.dtype.kind != "b" or (mask[:, 1:] & ~mask[:, :-1]).any():
        raise ValueError("Physical window mask re-enters after an invalid boundary")
    active = mask[:, 1:horizon]
    if ((np.diff(tape["episode_id"][:, :horizon])[active] != 0).any()
            or (np.diff(tape["cursor"][:, :horizon])[active] != 1).any()):
        raise ValueError("Scored physical window crosses its actual episode or source cursor")


def physical_groups(tape, horizon):
    sorted_sources(tape, horizon)
    valid = tape["mask"][:, horizon - 1]
    first = tape["current_contact_mode"][:, 0].astype(np.int8)
    end_key = "end_contact_mode" if "end_contact_mode" in tape else "contact_mode"
    modes = tape[end_key][:, :horizon].astype(np.int8)
    label = tape["contact_label_valid"][:, :horizon]
    known_init = tape["current_contact_known"][:, 0].astype(bool)
    known = known_init & label.all(axis=1) & valid
    previous = np.column_stack((first, modes[:, :-1]))
    changes = modes != previous
    right_bit_switches = ((modes ^ previous) & 2) != 0
    left_to_right = (first == 1) & (modes[:, -1] == 2)
    right_to_left = (first == 2) & (modes[:, -1] == 1)
    start_right = (first & 2) != 0
    first_right = (modes[:, 0] & 2) != 0
    result = {
        "all": valid,
        "bilateral": valid & ((modes == 3) & label).any(1),
        "start_mode_unknown": valid & ~known_init,
    }
    prefix = "" if end_key == "end_contact_mode" else "interval_proxy/"
    result.update({prefix + key: val for key, val in {
        "left_stable": known & (first == 1) & (modes == 1).all(1),
        "right_stable": known & (first == 2) & (modes == 2).all(1),
        "bilateral_stable": known & (first == 3) & (modes == 3).all(1),
        "right_onset_first": valid & known_init & label[:, 0] & ~start_right & first_right,
        "contact_switch": known & changes.any(1),
        "right_toggle": known & right_bit_switches.any(1),
        "right_toggle_twice": known & (right_bit_switches.sum(1) >= 2),
        "load_transfer": known & (left_to_right | right_to_left),
        "left_to_right": known & left_to_right,
        "right_to_left": known & right_to_left,
    }.items()})
    if "distribution" in tape:
        result["cold_start"] = valid & (tape["distribution"][:, 0] == 2)
    return result, ("measured_solver_endpoint" if not prefix else "whole_interval_contact_proxy")


def _errors(actual, predicted):
    result = dict(
        object_position_mm=np.linalg.norm(actual[:, 116:119] - predicted[:, 116:119], axis=-1) * 1000.,
        object_rotation_deg=rotation_error_deg(actual[:, 119:128], predicted[:, 119:128]),
        object_linear_velocity_m_s=np.linalg.norm(actual[:, 128:131] - predicted[:, 128:131], axis=-1),
        object_angular_velocity_rad_s=np.linalg.norm(actual[:, 131:134] - predicted[:, 131:134], axis=-1),
    )
    invalid = ~np.isfinite(predicted).all(axis=-1)
    for values in result.values():
        values[invalid] = np.nan
    return result


def _vector_scores(predicted, measured):
    finite = np.isfinite(predicted).all(-1) & np.isfinite(measured).all(-1)
    axis = np.argmax(np.abs(measured), axis=-1)
    offset = np.arange(len(axis))
    denominator = np.linalg.norm(measured, axis=-1)
    magnitude = np.linalg.norm(predicted, axis=-1)
    dot = np.sum(predicted * measured, axis=-1)
    return dict(measured=denominator, predicted=magnitude,
                ratio=np.where(finite & (denominator > 0), magnitude / np.maximum(denominator, 1.e-15), np.nan),
                direction=np.where(finite & (denominator > 0),
                                   np.sign(predicted[offset, axis]) == np.sign(measured[offset, axis]), np.nan),
                cosine=np.where(finite & (denominator > 0),
                                dot / (np.maximum(denominator, 1.e-8) * np.maximum(magnitude, 1.e-8)), np.nan))


def evaluate_motion(tape, predictions, baseline, *, draws, seed):
    all_horizons, onset_data = {}, None
    for h in HORIZONS:
        if h > tape["mask"].shape[1]:
            break
        t = h - 1
        groups, contact_source = physical_groups(tape, h)
        actual = tape["measured"][:, t]
        errors = {name: _errors(actual, forecast[:, t]) for name, forecast in predictions.items()}
        base = errors.get(baseline, {})
        by_group = {}
        for group, include in groups.items():
            raw = np.flatnonzero(include)
            ids = _clip_indices(include, tape) if group.endswith("right_onset_first") and h == 1 else raw
            episodes = _episodes(tape, ids)
            paired_rows = {}
            report = dict(observed_windows=len(raw), scored_windows=len(ids), distinct_physical_episodes=len(np.unique(episodes)),
                          models=paired_rows)
            for name, metrics in errors.items():
                values = {key: _summary(metric[ids]) for key, metric in metrics.items()}
                comparisons = {}
                primary = (
                    h == 1 and group.endswith("right_onset_first")
                    or h == 4 and group.split("/")[-1] in
                    ("all", "right_stable", "contact_switch", "bilateral", "load_transfer", "right_toggle", "cold_start"))
                if primary and name != baseline and base:
                    for key, metric in metrics.items():
                        comparisons[key] = episode_interval(metric[ids], episodes, baseline=base[key][ids], draws=draws,
                                                            seed=_seed(seed, h, group, key))
                paired_rows[name] = dict(errors=values, paired_error_p95_vs_baseline=comparisons)
                if group.endswith("right_onset_first") and h == 1:
                    init = tape["initial"][ids, 131:134]
                    measured = tape["measured"][ids, 0, 131:134] - init
                    predicted = predictions[name][ids, 0, 131:134] - init
                    predicted[~np.isfinite(predictions[name][ids, 0]).all(-1)] = np.nan
                    response = _vector_scores(predicted, measured)
                    obs, pred = response["measured"], response["predicted"]
                    signed = pred - obs
                    paired_rows[name]["right_onset_delta_omega_rad_s"] = dict(
                        measured_change_norm=_summary(obs), predicted_change_norm=_summary(pred),
                        bias_prediction_minus_measured=episode_interval(signed, episodes, draws=draws, statistic=.5,
                                                                      seed=_seed(seed, "onset", "bias")),
                        magnitude_ratio=episode_interval(response["ratio"], episodes, draws=draws, statistic=.5,
                                                         seed=_seed(seed, "onset", "ratio")),
                        direction_agreement=episode_interval(response["direction"], episodes, draws=draws, statistic=None,
                                                             seed=_seed(seed, "onset", "direction")),
                        cosine=_summary(response["cosine"]))
                    if name != baseline and baseline in predictions:
                        baseline_bias = np.linalg.norm(predictions[baseline][ids, 0, 131:134] - init, axis=-1) - obs
                        paired_rows[name]["right_onset_bias_delta_vs_baseline"] = episode_interval(
                            np.abs(signed), episodes, baseline=np.abs(baseline_bias), draws=draws, statistic=.5,
                            seed=_seed(seed, "onset", "baseline_bias"))
                    if onset_data is None:
                        onset_data = dict(row=ids, source_episode=tape["episode_id"][ids, 0], cursor=tape["cursor"][ids, 0],
                                          initial_angular_velocity=init, measured_delta=measured)
                    onset_data[f"prediction/{name}"] = predicted
            by_group[group] = report
        all_horizons[str(h)] = dict(contact_source=contact_source, groups=by_group)
    return all_horizons, onset_data


def _rotation_vector(first, second):
    from scipy.spatial.transform import Rotation

    result = np.full((len(first), 3), np.nan)
    m, p = first.reshape(-1, 3, 3), second.reshape(-1, 3, 3)
    finite = np.isfinite(m).all((1, 2)) & np.isfinite(p).all((1, 2))
    rows = np.flatnonzero(finite)
    difference = p[rows] @ m[rows].swapaxes(-1, -2)
    valid = np.linalg.det(difference) > 0.
    if valid.any():
        result[rows[valid]] = Rotation.from_matrix(difference[valid]).as_rotvec() * 180. / np.pi
    return result


def _effects(states, plus, minus):
    result = {"position_mm": (states[plus, 116:119] - states[minus, 116:119]) * 500.,
              "rotation_deg": _rotation_vector(states[minus, 119:128], states[plus, 119:128]) * .5,
              "angular_velocity_rad_s": (states[plus, 131:134] - states[minus, 131:134]) * .5}
    finite = np.isfinite(states[plus]).all(-1) & np.isfinite(states[minus]).all(-1)
    for value in result.values():
        value[~finite] = np.nan
    return result


def _hands(direction):
    single = (direction >= 0) & (direction < 52)
    left = (direction < 20) | ((direction >= 40) & (direction < 43)) | ((direction >= 46) & (direction < 49))
    return dict(all=np.ones(len(direction), dtype=bool), left=single & left, right=single & ~left, coupled=~single)


def evaluate_finite_interventions(tape, predictions, noise, baseline, *, draws, seed):
    sorted_sources(tape, tape["mask"].shape[1])
    plus, minus = [np.flatnonzero(tape["arm"] == arm) for arm in (2, 3)]
    plus, minus = [rows[np.argsort(tape["source_case"][rows])] for rows in (plus, minus)]
    source = tape["source_case"][plus]
    if (len(source) == 0 or len(np.unique(source)) != len(source) or
            not np.array_equal(source, tape["source_case"][minus]) or
            not np.array_equal(tape["episode_id"][plus, 0], tape["episode_id"][minus, 0]) or
            not np.array_equal(tape["direction_id"][plus], tape["direction_id"][minus]) or
            not np.array_equal(tape["cursor"][plus, 0], tape["cursor"][minus, 0])):
        raise ValueError("Finite intervention arms disagree on their registered source identity")
    exact_start = np.isfinite(tape["initial"][plus]).all(-1) & (tape["initial"][plus] == tape["initial"][minus]).all(-1)
    groups, result = _hands(tape["direction_id"][plus]), {}
    episodes = _episodes(tape, plus)
    for h in HORIZONS:
        if h > tape["mask"].shape[1]:
            break
        t = h - 1
        measured = _effects(tape["measured"][:, t], plus, minus)
        physical = tape["mask"][plus, t] & tape["mask"][minus, t] & exact_start
        issued = np.abs(tape["issued"][plus, :h] - tape["issued"][minus, :h]).max((1, 2)) > 2.e-5
        physical &= issued
        labels = tape["contact_label_valid"][:, :h]
        mode_key = "end_contact_mode" if "end_contact_mode" in tape else "contact_mode"
        modes = tape[mode_key][:, :h]
        known_initial = tape["current_contact_known"][:, 0]
        modes_match = (modes[plus] == modes[minus]).all(-1)
        initial_match = (modes[plus] == tape["current_contact_mode"][plus, :1]).all(-1)
        known = labels[plus].all(-1) & labels[minus].all(-1) & known_initial[plus] & known_initial[minus]
        stable = modes_match & initial_match & known
        regimes = dict(all=physical, measured_stable_contact_intervention=physical & stable,
                       measured_contact_change_intervention=physical & known & ~stable)
        report = {}
        witness = (noise or {}).get("horizons", {}).get(str(h))
        if witness is not None:
            count = len(noise["episode"])
            identities = {"episode": tape["episode_id"][plus, 0], "reference_cursor": tape["cursor"][plus, 0],
                          "direction_id": tape["direction_id"][plus]}
            if source.min() < 0 or source.max() >= count or any(
                    not np.array_equal(_numpy(noise[key])[source], value) for key, value in identities.items()):
                raise ValueError("Repeat-noise witness and branch operation have different physical source identities")
        model = {name: _effects(estimate[:, t], plus, minus) for name, estimate in predictions.items()}
        for cohort, mask in regimes.items():
            cells = {}
            for hand, side in groups.items():
                for channel, value in measured.items():
                    floor = RESPONSE_FLOORS[channel]
                    noise_field = {"position_mm": ("object_position", 1000.),
                                   "rotation_deg": ("object_rotation", 180. / np.pi)}.get(channel)
                    used_noise = witness is not None and noise_field is not None
                    threshold = floor
                    if used_noise:
                        key, scale = noise_field
                        threshold = np.maximum(floor, 5. * np.linalg.norm(_numpy(witness["noise"][key])[source], axis=-1) * scale)
                    active = mask & side & (np.linalg.norm(value, axis=-1) >= threshold)
                    selected = np.flatnonzero(active)
                    found = {}
                    for name, estimate in model.items():
                        statistics = _vector_scores(estimate[channel][active], value[active])
                        key = [h, cohort, hand, channel]
                        used_draws = draws if h in (1, 4) else 0
                        result_for_model = dict(
                            measured_magnitude=_summary(statistics["measured"]), predicted_magnitude=_summary(statistics["predicted"]),
                            magnitude_ratio=episode_interval(statistics["ratio"], episodes[active], draws=used_draws, statistic=.5,
                                                             seed=_seed(seed, *key, "ratio")),
                            direction_agreement=episode_interval(statistics["direction"], episodes[active], draws=used_draws,
                                                                 statistic=None, seed=_seed(seed, *key, "direction")),
                            cosine=episode_interval(statistics["cosine"], episodes[active], draws=used_draws, statistic=.5,
                                                     seed=_seed(seed, *key, "cosine")))
                        if baseline in model and name != baseline:
                            reference = _vector_scores(model[baseline][channel][active], value[active])
                            result_for_model["paired_delta_direction_vs_baseline"] = episode_interval(
                                statistics["direction"], episodes[active], baseline=reference["direction"], draws=used_draws,
                                statistic=None, seed=_seed(seed, *key, "paired_direction"))
                            result_for_model["paired_delta_absolute_ratio_error_vs_baseline"] = episode_interval(
                                np.abs(statistics["ratio"] - 1.), episodes[active],
                                baseline=np.abs(reference["ratio"] - 1.), draws=used_draws, statistic=.5,
                                seed=_seed(seed, *key, "paired_ratio"))
                        found[name] = result_for_model
                    cells.setdefault(hand, {})[channel] = dict(
                        registered_pairs=int(side.sum()), mismatched_packed_start=int((~exact_start & side).sum()),
                        physical_pairs=len(selected), distinct_physical_episodes=len(np.unique(episodes[active])),
                        eligible_before_magnitude=int((mask & side).sum()), repeat_noise_filter=used_noise,
                        minimum_half_difference=floor, models=found)
            report[cohort] = cells
        result[str(h)] = report
    return result


def _gradient_source(path, name, gate, *, draws, seed):
    if not path.is_file() or not gate:
        return None
    source = _read(path)
    data = {}
    ordered = sorted(int(k) for k in source["horizons"])
    groups = _hands(_numpy(source["direction_id"]))
    episode = _numpy(source["episode"])
    for i, h in enumerate(ordered):
        row = source["horizons"][str(h)]
        values = {}
        for channel, physical in row["truth"].items():
            actual, predicted = _numpy(physical), _numpy(source["raw_action_jvp"][channel][i])
            for hand, members in groups.items():
                mask = members & _numpy(row["strong"][channel])
                scores = _vector_scores(predicted[mask], actual[mask])
                finite = np.isfinite(predicted).all(-1)
                values.setdefault(hand, {})[channel] = dict(
                    physical_effective_cases=int(mask.sum()), distinct_physical_episodes=len(np.unique(episode[mask])),
                    nonfinite_model_responses=int((mask & ~finite).sum()),
                    distinct_compared_episodes=len(np.unique(episode[mask & finite])),
                    direction_agreement=episode_interval(scores["direction"], episode[mask], draws=draws, statistic=None,
                                                         seed=_seed(seed, h, channel, hand, "dir")),
                    cosine_median=episode_interval(scores["cosine"], episode[mask], draws=draws, statistic=.5,
                                                   seed=_seed(seed, h, channel, hand, "cos")),
                    magnitude_ratio=episode_interval(scores["ratio"], episode[mask], draws=draws, statistic=.5,
                                                     seed=_seed(seed, h, channel, hand, "mag")))
        data[str(h)] = values
    return dict(checkpoint=name, per_horizon=data, evidence_sha256=digest(path), gate_record=gate["horizons"].get("4"))


def analyze(directory, role, model_names, baseline, output, *, draws, seed):
    report_path = directory / "qualification.json"
    report = read_json(report_path)
    expected = {"development": "development", "same_stage": "supplemental_same_stage_episodes"}.get(role, "qualification")
    if report["split"] != expected or report.get("policy_updates") != 0 or report.get("critic_updates") != 0:
        raise ValueError(f"{role}: wrong frozen evidence split or nonzero Actor/Critic updates")
    tape_file = directory / "physical_tapes.pt"
    tapes = {name: _np_dict(row) for name, row in _read(tape_file).items()}
    predictions, checkpoints = {}, {}
    for label, key in model_names.items():
        exact_model = report["models"].get(key, {})
        path = directory / "predictions" / f"{key}.pt"
        if exact_model.get("status") != "COMPARED" or not path.is_file():
            continue
        predictions[label] = _np_dict(_read(path))
        checkpoints[label] = dict(key=key, sha256=exact_model.get("checkpoint_sha256"), update=exact_model.get("update"),
                                  prediction_sha256=digest(path))
    results = {}
    for cohort, tape in tapes.items():
        selected = {name: members[cohort] for name, members in predictions.items() if cohort in members}
        if any(value.shape != tape["measured"].shape for value in selected.values()):
            raise ValueError(f"{cohort}: mismatched model and physical tape axes")
        if cohort == "contact_perturbed" and "arm" in tape:
            gradients = directory / "physical_gradients.pt"
            noise = _read(gradients) if gradients.is_file() else None
            results[cohort] = dict(finite_interventions=evaluate_finite_interventions(tape, selected, noise, baseline,
                                                                                     draws=draws, seed=seed))
        else:
            summary, arrays = evaluate_motion(tape, selected, baseline, draws=draws, seed=seed)
            results[cohort] = dict(horizons=summary)
            if arrays:
                np.savez_compressed(output / f"onset_h1_{role}_{cohort}.npz", **arrays)
        results[cohort]["archived_pose_all_groups"] = {
            label: {k: {field: row["predictors"]["all"][field] for field in POSE_CHANNELS}
                    for k, row in report["models"][definition["key"]]["predictions"][cohort].items() if int(k) in HORIZONS}
            for label, definition in checkpoints.items() if cohort in predictions[label]}
    gradients = {}
    for label, definition in checkpoints.items():
        key = definition["key"]
        if key == report["primary"]:
            artifact_path, gate = directory / "physical_gradients.pt", report.get("gradients")
        else:
            artifact_path = directory / f"physical_gradients_{key}.pt"
            gate = report["models"][key].get("gradients")
        source = _gradient_source(artifact_path, key, gate, draws=draws, seed=seed)
        if source is not None:
            gradients[label] = source
    return dict(role=role, report_sha256=digest(report_path), physical_tapes_sha256=digest(tape_file),
                qualification_status=report["status"], independent_gates=report.get("gates"),
                frozen_source_episodes=report["source_episodes"], source_checkpoints=checkpoints,
                primary_model_key=report["primary"], matching_baseline=baseline if baseline in predictions else None,
                missing_models=[name for name in model_names if name not in predictions], cohorts=results,
                formal_local_gradients=gradients)


def named_list(values):
    return dict(item.split("=", 1) for item in values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", action="append", required=True, help="ROLE=locked evaluator directory")
    parser.add_argument("--model", action="append", default=[], help="display label=locked evaluator key")
    parser.add_argument("--baseline", default="D0-14k")
    parser.add_argument("--bootstrap-draws", default=400, type=int)
    parser.add_argument("--seed", default=7931, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    inputs = named_list(args.cohort)
    if len(inputs) != len(args.cohort) or not set(inputs) <= set(ROLES) or not 0 <= args.bootstrap_draws <= 10000:
        raise ValueError("Use distinct registered cohort roles and nonnegative bounded bootstrap draws")
    model_names = named_list(args.model) if args.model else DEFAULT_MODELS
    if (not args.model and any("locked" in read_json(Path(path) / "qualification.json")["models"]
                               for path in inputs.values())):
        model_names = model_names | {"E4 locked": "locked"}
    args.output.mkdir(parents=True, exist_ok=False)
    roles = {role: analyze(Path(path), role, model_names, args.baseline, args.output, draws=args.bootstrap_draws,
                           seed=_seed(args.seed, role)) for role, path in inputs.items()}
    report = dict(schema="dexgym.e4.targeted_physical_metrics.v1", bootstrap_unit="original physical episode",
                  bootstrap_draws=args.bootstrap_draws, random_seed=args.seed, policy_updates=0, critic_updates=0,
                  evaluation_roles_left_separate=True, model_keys=model_names, baseline=args.baseline, roles=roles,
                  h4_formal_thresholds=POSE_LIMITS[4],
                  interpretation=dict(
                      onset="H1 only; same exact endpoint-derived right acquire; deduplicate by run, episode and cursor",
                      transfer="Unilateral loaded hand at start and opposite at end; endpoint bit proxy for load transfer",
                      interval_proxy="Whole-control contact aggregation; endpoint onset is unavailable on these tapes",
                      finite_interventions="Half difference on actual valid plus and minus issued-command tapes",
                      uncertainty="Paired bootstrap over true source episodes. Missing endpoints produce explicit denominators."))
    (args.output / "targeted_evaluation.json").write_text(
        json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({role: data["qualification_status"] for role, data in roles.items()}))


if __name__ == "__main__":
    main()
