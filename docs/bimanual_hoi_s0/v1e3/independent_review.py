"""Read-only independent review of V1-E.3 saved solver and qualification data."""

import argparse
from hashlib import file_digest, sha256
import json
from math import pi
from pathlib import Path

import numpy as np
import torch


HORIZONS = (1, 2, 4, 8, 16, 32)
FLOORS = {"object_position": .00005, "object_rotation": .05 * pi / 180.}
ROLLING_LIMITS = {1: (2., 2.), 4: (5., 5.), 8: (10., 10.)}


def require(works, message):
    if not works:
        raise ValueError(message)


def digest(path):
    with Path(path).open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def _load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _num(value):
    return value.numpy() if torch.is_tensor(value) else np.asarray(value)


def _summary(values):
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    return dict(count=int(len(finite)), nonfinite=int(len(values) - len(finite)),
                mean=float(np.mean(finite)) if len(finite) else None,
                rms=float(np.sqrt(np.mean(np.square(finite)))) if len(finite) else None,
                median=float(np.quantile(finite, .5)) if len(finite) else None,
                p90=float(np.quantile(finite, .9)) if len(finite) else None,
                p95=float(np.quantile(finite, .95)) if len(finite) else None,
                max=float(np.max(finite)) if len(finite) else None)


def _object_pose_errors(actual, future):
    """Compute geodesic angle from the relative matrix, stable near 0 and pi."""
    matrix_a = actual[:, 119:128].reshape(-1, 3, 3).astype(np.float64)
    matrix_b = future[:, 119:128].reshape(-1, 3, 3).astype(np.float64)
    relative = matrix_b @ matrix_a.swapaxes(-1, -2)
    skew = np.stack((relative[:, 2, 1] - relative[:, 1, 2], relative[:, 0, 2] - relative[:, 2, 0],
                     relative[:, 1, 0] - relative[:, 0, 1]), axis=-1)
    sine = .5 * np.linalg.norm(skew, axis=-1)
    cosine = .5 * (np.trace(relative, axis1=-2, axis2=-1) - 1.)
    angle = np.rad2deg(np.arctan2(sine, cosine))
    length = np.linalg.norm(actual[:, 116:119].astype(np.float64) - future[:, 116:119], axis=1) * 1000.
    bad = ~np.isfinite(future).all(-1)
    angle[bad], length[bad] = np.nan, np.nan
    return length, angle


def _match_stats(actual, expected, label, tolerance):
    for name, observed in actual.items():
        target = expected[name]
        equal = observed == target if observed is None or target is None or name in ("count", "nonfinite") else (
            abs(observed - target) <= tolerance)
        require(equal, f"{label}: {name} mismatches ({observed!r} vs {target!r})")


def _cohort_masks(tape, horizon):
    tick = horizon - 1
    valid = _num(tape["mask"]).astype(bool)
    require(not (valid[:, 1:] & ~valid[:, :-1]).any(), "Physical validity mask re-enters after a failed step")
    cursor, episode = (_num(tape[field]) for field in ("cursor", "episode_id"))
    require((np.diff(cursor)[valid[:, 1:]] == 1).all(), "A scored physical endpoint crosses a cursor discontinuity")
    require((np.diff(episode)[valid[:, 1:]] == 0).all(), "A scored physical endpoint crosses a reset")
    require(np.isfinite(_num(tape["initial"])).all() and np.isfinite(_num(tape["issued"])[valid]).all()
            and np.isfinite(_num(tape["measured"])[valid]).all(), "Valid source row contains a nonfinite label or command")
    flags = _num(tape["contact_label_valid"])[:, :horizon].astype(bool)
    initial = _num(tape["current_contact_mode"])[:, 0]
    known = _num(tape["current_contact_known"])[:, 0].astype(bool)
    endpoint = "end_contact_mode" in tape
    measured_mode = _num(tape["end_contact_mode"] if endpoint else tape["contact_mode"])[:, :horizon]
    use = valid[:, tick]
    switched = known & ((measured_mode != initial[:, None]) & flags).any(-1)
    switched |= ((np.diff(measured_mode) != 0) & flags[:, 1:] & flags[:, :-1]).any(-1)
    cohorts = dict(all=use, contact_switch=use & switched)
    for bit, name in enumerate(("none", "left", "right", "both")):
        cohorts[f"start_{name}"] = use & known & (initial == bit)
        timing = "end" if endpoint else "last_interval"
        cohorts[f"{timing}_{name}"] = use & flags[:, -1] & (measured_mode[:, -1] == bit)
    if "distribution" in tape:
        cohorts["distribution/cold_start"] = use & (_num(tape["distribution"])[:, 0] == 2)
    return cohorts


def audit_prediction(tapes, actual, report):
    all_checks = {}
    for cohort, expected in report.items():
        tape, predictions = tapes[cohort], _num(actual[cohort])
        measured = _num(tape["measured"])
        require(predictions.shape == measured.shape and predictions.shape[-1] == 134,
                f"{cohort}: Model predictions do not match the physical tape axes")
        physical = {}
        for h in HORIZONS:
            if str(h) not in expected:
                continue
            masks = _cohort_masks(tape, h)
            pose = _object_pose_errors(measured[:, h - 1], predictions[:, h - 1])
            for group, selected in masks.items():
                row = expected[str(h)]
                require(int(selected.sum()) == row["denominators"][group], f"{cohort}/H{h}/{group}: wrong physical count")
                count = len(np.unique(_num(tape["episode_id"])[selected, h - 1]))
                require(count == row["source_episodes"][group], f"{cohort}/H{h}/{group}: wrong episode count")
                for field, values in zip(("object_position_mm", "object_rotation_deg"), pose, strict=True):
                    measured_metrics = _summary(values[selected])
                    _match_stats(measured_metrics, row["predictors"][group][field], f"{cohort}/H{h}/{group}/{field}", .002)
                    if group == "all":
                        physical.setdefault(str(h), {})[field] = measured_metrics
            if h in ROLLING_LIMITS:
                metrics = physical[str(h)]
                object_gate = all(metrics[key]["count"] > 0 and metrics[key]["nonfinite"] == 0
                                  and metrics[key]["p95"] <= limit for key, limit in zip(
                                      ("object_position_mm", "object_rotation_deg"), ROLLING_LIMITS[h], strict=True))
                require(not expected[str(h)]["pose_pass"] or object_gate,
                        f"{cohort}/H{h}: overall prediction gate contradicts its recomputed object channels")
        all_checks[cohort] = physical
    return all_checks


class NativeHandLandmarks:
    """Read the same 42 named landmarks as NativeBatch using isolated position FK."""

    def __init__(self, model, layout):
        import mujoco

        self.model, self.layout = model, layout
        self.data = mujoco.MjData(model)
        self.anchors = layout.joint_ids.reshape(2, 5, 4)[..., [0, 2, 3]]

    def positions(self, states):
        import mujoco
        from scipy.spatial.transform import Rotation

        require(states.ndim == 2 and states.shape[1] == 134 and np.isfinite(states).all(),
                "Native landmark audit needs finite packed states")
        points = np.empty((len(states), 2, 21, 3), dtype=np.float64)
        if not len(states):
            return points
        matrix = states[:, 86:104].reshape(-1, 3, 3).astype(np.float64)
        orthogonality = np.max(np.abs(matrix @ matrix.swapaxes(-1, -2) - np.eye(3)))
        determinant = np.max(np.abs(np.linalg.det(matrix) - 1.))
        require(max(orthogonality, determinant) <= 2.e-4, "Packed wrist orientation is not a valid SO(3) state")
        wrist = Rotation.from_matrix(matrix).as_quat()[:, [3, 0, 1, 2]].reshape(-1, 2, 4)
        layout, data = self.layout, self.data
        for i, state in enumerate(states):
            data.qpos[layout.finger_qpos] = state[:40]
            data.qpos[layout.wrist_qpos[:, :3]] = state[80:86].reshape(2, 3)
            data.qpos[layout.wrist_qpos[:, 3:]] = wrist[i]
            mujoco.mj_kinematics(self.model, data)
            fingers = np.concatenate((data.xanchor[self.anchors], data.site_xpos[layout.tip_ids][..., None, :]), -2)
            points[i, :, 0] = data.xpos[layout.wrist_ids]
            points[i, :, 1:] = fingers.reshape(2, 20, 3)
        return points


def audit_native_keypoints(kinematics, tapes, predictions, report):
    result = {}
    for cohort, scores in report.items():
        h4 = scores.get("4")
        if h4 is None:
            continue
        data = tapes[cohort]
        groups = _cohort_masks(data, 4)
        truth = _num(data["measured"])[:, 3]
        forecast = _num(predictions[cohort])[:, 3]
        valid = groups["all"] & np.isfinite(forecast).all(-1)
        distance = kinematics.positions(truth[valid]) - kinematics.positions(forecast[valid])
        maximum_mm = np.full(len(truth), np.nan)
        maximum_mm[valid] = np.linalg.norm(distance, axis=-1).max(axis=(1, 2)) * 1000.
        summaries = {}
        for name, selected in groups.items():
            stats = _summary(maximum_mm[selected])
            _match_stats(stats, h4["predictors"][name]["keypoint_mm"], f"{cohort}/H4/{name}/Native keypoint", .002)
            summaries[name] = {"physical_windows": int(selected.sum()), **stats}
        result[cohort] = summaries
    return result


def _direction_groups(direction):
    one = (direction >= 0) & (direction < 52)
    left = (direction < 20) | ((40 <= direction) & (direction < 43)) | ((46 <= direction) & (direction < 49))
    return {"all": np.ones_like(one), "left": one & left, "right": one & ~left, "multi": ~one}


def audit_gradients(path, gradient_report, tapes):
    from scipy.spatial.transform import Rotation

    result = {}
    payload = _load(path)
    ordered_horizons = sorted(int(h) for h in payload["horizons"])
    eps = _num(payload["epsilon"]).reshape(-1, 1)
    episode = _num(payload["episode"])
    directions = _num(payload["direction_id"])
    groups = _direction_groups(directions)
    tape = tapes["contact_perturbed"]
    source = _num(tape["source_case"]).reshape(-1, 2)
    arms = _num(tape["arm"]).reshape(-1, 2)
    require(np.array_equal(source[:, 0], np.arange(len(episode))) and (source[:, 0] == source[:, 1]).all()
            and (arms == (2, 3)).all(), "Measured plus/minus source ordering or branch identities changed")
    require((_num(tape["episode_id"])[:, 0].reshape(-1, 2) == episode[:, None]).all(),
            "Gradient rows cannot be matched to measured physical episodes")
    state = _num(tape["measured"]).reshape(len(source), 2, -1, 134)
    for index, h in enumerate(ordered_horizons):
        raw = payload["horizons"][str(h)]
        reference = gradient_report["horizons"][str(h)]
        eligible = _num(raw["eligible"]).astype(bool)
        require(int(eligible.sum()) == reference["eligible"], "Qualification uses a different eligible response denominator")
        outcomes = {}
        for channel, floor in FLOORS.items():
            truth, noise, model = (_num(raw["truth"][channel]), _num(raw["noise"][channel]),
                                   _num(payload["raw_action_jvp"][channel])[index])
            selected = eligible & np.isfinite(truth).all(-1)
            if channel == "object_position":
                direct = (state[:, 0, h - 1, 116:119] - state[:, 1, h - 1, 116:119]) / (2. * eps)
                direct = direct[selected]
            elif selected.any():
                p = state[selected, 0, h - 1, 119:128].reshape(-1, 3, 3).astype(np.float64)
                m = state[selected, 1, h - 1, 119:128].reshape(-1, 3, 3).astype(np.float64)
                direct = Rotation.from_matrix(p @ m.swapaxes(-1, -2)).as_rotvec() / (2. * eps[selected])
            else:
                direct = truth[selected]
            require(np.allclose(direct, truth[selected], atol=3.e-6, rtol=3.e-5),
                    f"H{h}: numerical physical {channel} response disagrees with measured plus/minus")
            strong = eligible & (np.linalg.norm(eps * truth, axis=-1)
                                 >= np.maximum(5. * np.linalg.norm(noise, axis=-1), floor))
            require(np.array_equal(strong, _num(raw["strong"][channel])), f"H{h}: repeat-noise filtering changed")
            groups_checked = {}
            for group, include in groups.items():
                valid = strong & include & np.isfinite(model).all(-1)
                target = reference["groups"][group][channel]
                require(int(valid.sum()) == target["compared"], f"H{h}/{group}/{channel}: evaluated denominator changed")
                if not valid.any():
                    continue
                true, prediction = truth[valid], model[valid]
                axis = np.argmax(np.abs(true), axis=-1)
                idx = np.arange(len(axis))
                sign = float(np.mean(np.sign(true[idx, axis]) == np.sign(prediction[idx, axis])))
                dot = np.sum(true * prediction, axis=-1)
                cosine = dot / np.maximum(np.linalg.norm(true, axis=-1), 1.e-8) / np.maximum(
                    np.linalg.norm(prediction, axis=-1), 1.e-8)
                median = float(np.median(cosine))
                require(abs(target["direction_agreement"] - sign) <= 1.e-6
                        and abs(target["cosine_median"] - median) <= 2.e-5,
                        f"H{h}/{group}/{channel}: gradient signs or cosine disagree")
                groups_checked[group] = dict(compared=int(valid.sum()), distinct_physical_episodes=len(np.unique(episode[valid])),
                                             direction_agreement=sign, cosine_median=median,
                                             positive_dot_fraction=float((dot > 0).mean()))
            outcomes[channel] = groups_checked
        recomputed_pass = all(outcomes.get(ch, {}).get(side, {}).get("compared", 0) >= 24
                              and outcomes[ch][side]["direction_agreement"] >= .8
                              and outcomes[ch][side]["cosine_median"] >= .7
                              and reference["groups"][side][ch]["nonfinite_model_response"] == 0
                              for ch in FLOORS for side in ("all", "left", "right"))
        require(recomputed_pass == reference["pass"], f"H{h}: signed action-response gate disagrees with raw evidence")
        result[str(h)] = dict(pass_=recomputed_pass, channels=outcomes)
    return result


def review_snapshot_branches(root, registrations):
    root = Path(root)
    hashes = {Path(item["path"]).name: item["sha256"] for item in registrations}
    packets = sorted(root.glob("branches-*.pt"))
    require(packets and {path.name for path in packets} == {name for name in hashes if name.startswith("branches-")},
            "Missing or additional registered snapshot branch files")
    cache, exact_total, total, complete, substeps, reported_all_lanes = {}, 0, 0, 0, 0, 0
    for path in packets:
        require(digest(path) == hashes.get(path.name), f"Unregistered or changed physical branch {path.name}")
        metadata_path = path.with_suffix(".json")
        details = _json(metadata_path)
        origin = root / f"{details['source_snapshot_id']}-snapshot.pt"
        require(digest(origin) == hashes.get(origin.name), f"Unregistered source snapshot {origin.name}")
        if origin not in cache:
            cache[origin] = _load(origin)["snapshot"]
        source = cache[origin]["fields"]
        packet = _load(path)
        restored = packet["restored_snapshot"]["fields"]
        require(source.keys() == restored.keys() and {
            "physics.qpos", "physics.qvel", "physics.qacc_warmstart", "progress.cursor"} <= source.keys(),
            "Cannot verify exact solver warm start and task memory")
        rows = np.repeat(_num(packet["source_snapshot_rows"]), 4)
        field_match = []
        for name, captured in restored.items():
            actual, expected = _num(captured).reshape(len(rows), -1), _num(source[name])[rows].reshape(len(rows), -1)
            equality = ((actual == expected) & np.isfinite(actual) & np.isfinite(expected)).all(-1)
            require(np.array_equal(equality.reshape(-1, 4), _num(packet["solver_match_fields"][name])),
                    f"{path.name}: stored field parity for {name} disagrees with restored bytes")
            field_match.append(equality)
        exact = np.stack(field_match).all(0).reshape(-1, 4)
        require(np.array_equal(exact, _num(packet["solver_match"])), f"{path.name}: combined snapshot match disagrees")
        total += exact.size
        exact_total += int(exact.sum())
        elapsed = _num(packet["trace"]["elapsed_seconds"])
        complete += int(np.isclose(elapsed, .02, atol=2.e-5, rtol=0).sum())
        substeps += int(np.maximum(0, np.rint(np.where(np.isfinite(elapsed), elapsed, 0) / .002)).sum())
        reported_all_lanes += int(details["physical_solver_substeps"])
    return dict(branch_packets=len(packets), evaluated_lanes=total, exactly_restored_lanes=exact_total,
                completed_selected_branch_controls_from_clock=complete, selected_branch_substeps_from_clock=substeps,
                sidecar_reported_substeps_including_filler_lanes=reported_all_lanes)


def review_releases(roots):
    """Recount measured physical commands and clocks once per distinct sealed shard."""
    releases = []
    roots = [Path(path) for path in roots]
    used, reference_frames = set(), {}
    for root in roots:
        manifest = _json(root / "manifest.json")
        require(manifest["status"] == "PASS", f"Unsealed replay at {root}")
        prefix = manifest["episode_prefix"]
        require(prefix not in used, f"Duplicate physical acquisition prefix: {prefix}")
        used.add(prefix)
        split = manifest["split"]
        admitted = {frame for low, hi in manifest["reference_ranges"] for frame in range(low, hi)}
        require(all(not admitted & other for role, other in reference_frames.items() if role != split),
                "Train/development/qualification reference intervals overlap")
        reference_frames.setdefault(split, set()).update(admitted)
        seen_episodes, attempted, valid, solver_substeps, offset = set(), 0, 0, 0, 0
        for row in manifest["shards"]:
            shard_file = root / row["file"]
            require(digest(shard_file) == row["sha256"] and row["first_tick"] == offset, "Physical shard bytes or order changed")
            payload = _load(shard_file)
            require(payload["split"] == split and payload["run_id"] == manifest["run_id"]
                    and payload["first_tick"] == offset, "Mismatched shard identity")
            data = payload["data"]
            bits, clocks = (_num(data[name]) for name in ("valid", "physical_substeps"))
            require(clocks.shape == bits.shape == (row["steps"], manifest["lane_count"]), "Invalid physical control dimensions")
            require((clocks[bits] == 10).all(), "A valid row did not consume ten actual physics substeps")
            require(int(bits.sum()) == row["valid"], "Valid transitions differ from physical shard receipt")
            require(set(np.unique(_num(data["cursor"]))).issubset(admitted), "Source cursor lies outside its registered split")
            seen_episodes.update(np.unique(_num(data["episode_id"])).tolist())
            offset += row["steps"]
            attempted += bits.size
            valid += int(bits.sum())
            solver_substeps += int(clocks.sum())
        summary = _json(root / manifest["audit"])
        require(digest(root / manifest["audit"]) == manifest["audit_sha256"], "Physical replay audit hash differs")
        require((attempted, valid, solver_substeps, len(seen_episodes)) == (
            summary["attempted_controls"], summary["valid_transitions"], summary["solver_substeps"],
            summary["physical_episodes"]), "Physical release totals do not equal observed raw clocks and identities")
        releases.append(dict(path=str(root), split=split, episode_prefix=prefix, attempted=attempted, valid=valid,
                             physical_solver_substeps=solver_substeps, observed_unique_episodes=len(seen_episodes)))
    return releases


@torch.no_grad()
def review_recurrence(checkpoint, tape, recorded, expected_sha):
    """Replay a fixed set of CPU model witnesses without handing it the true future."""
    from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
    from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.basic_dynamics.train import load_world_model

    require(digest(checkpoint) == expected_sha, "Primary model differs from the frozen independent checkpoint")
    model, payload = load_world_model(checkpoint, load_object_asset("cube1").load_model(), "cpu")
    require(all(payload[name] == 0 for name in ("actor_updates", "critic_updates", "policy_updates")),
            "Primary World Model checkpoint includes unexpected learner updates")
    eligible = torch.where(tape["mask"][:, 3])[0]
    require(len(eligible), "No complete H4 reference witness")
    rows = eligible[torch.linspace(0, len(eligible) - 1, min(16, len(eligible))).round().long()]
    x = tape["initial"][rows]
    previous, sim = tape["initial_previous_wrist"][rows], tape["sim"][rows]
    expected = recorded[rows, :4]
    maximum = 0.
    for tick in range(4):
        command = tape["issued"][rows, tick]
        x = model(x, command, previous, sim)
        previous = command[:, 40:]
        finite = torch.isfinite(expected[:, tick]).all(-1)
        require(torch.equal(torch.isfinite(x).all(-1), finite), "Independent CPU recurrence changes its finite outcome")
        if finite.any():
            error = (x[finite] - expected[finite, tick]).abs()
            maximum = max(maximum, float(error.max()))
            require(torch.allclose(x[finite], expected[finite, tick], rtol=2.e-3, atol=2.e-3),
                    "Saved prediction diverges from the loaded model with only initial state and issued actions")
    return dict(controls_per_witness=4, witnesses=len(rows), maximum_absolute_state_component_difference=maximum,
                cpu_tolerance_atol=2.e-3, cpu_tolerance_rtol=2.e-3, checkpoint_sha256=expected_sha)


def review(directory, *, releases=(), model_names=None, contact_source=None, primary_checkpoint=None,
           evidence_split="qualification", native_keypoints=False):
    root = Path(directory)
    report = _json(root / "qualification.json")
    require(evidence_split in ("qualification", "development") and report["split"] == evidence_split
            and report["policy_updates"] == report["critic_updates"] == 0,
            "Expected the explicitly selected physical evaluation split and zero actor/critic optimizer updates")
    raw = _load(root / "physical_tapes.pt")
    names = [report["primary"]] if model_names is None else model_names
    forecasts = {}
    landmarks = None
    keypoints = None
    if native_keypoints:
        import mujoco

        from dexgym.tasks.direct.bimanual_hoi_s0.assets.build_assets import _assemble
        from dexgym.tasks.direct.bimanual_hoi_s0.physics.contract import Layout
        scene_xml, meshes = _assemble(ground=False)
        scene_sha = sha256(scene_xml.encode()).hexdigest()
        verified_scene_manifests = 0
        for release in report["registration"]["replay"]:
            manifest_path = Path(release["path"])
            if manifest_path.is_file():
                require(digest(manifest_path) == release["sha256"] and
                        _json(manifest_path)["scene_sha256"] == scene_sha,
                        "Native landmark scene differs from the frozen physical release")
                verified_scene_manifests += 1
        model = mujoco.MjModel.from_xml_string(scene_xml, dict(meshes))
        landmarks = NativeHandLandmarks(model, Layout(model))
        keypoints = dict(horizon=4, landmarks_per_state=42, compiled_scene_xml_sha256=scene_sha,
                         verified_scene_manifests=verified_scene_manifests,
                         motion_method="Native MuJoCo position kinematics in scratch MjData", models={})
    for name in names:
        named = report["models"][name]
        require(named["status"] == "COMPARED", f"No independent physical prediction for {name}")
        rows = _load(root / "predictions" / f"{name}.pt")
        forecasts[name] = audit_prediction(raw, rows, named["predictions"])
        if landmarks is not None:
            keypoints["models"][name] = audit_native_keypoints(landmarks, raw, rows, named["predictions"])
    gradients = audit_gradients(root / "physical_gradients.pt", report["gradients"], raw) if report["gradients"] else None
    snapshots = (review_snapshot_branches(contact_source, report["registration"]["contact"])
                 if contact_source is not None else None)
    recurrence = None
    if primary_checkpoint is not None:
        name = report["primary"]
        recorded = _load(root / "predictions" / f"{name}.pt")["continuous"]
        recurrence = review_recurrence(primary_checkpoint, raw["continuous"], recorded,
                                       report["registration"]["candidates"][name]["checkpoint"]["sha256"])
    return dict(status="RECOMPUTED", evidence_scope="DEVELOPMENT_ONLY" if evidence_split == "development" else "QUALIFICATION",
                official_status=report["status"], primary=report["primary"],
                object_pose_and_denominator_recalculation=forecasts, matched_gradient_recalculation=gradients,
                native_keypoint_recalculation=keypoints,
                matched_snapshot_recalculation=snapshots,
                causal_recurrence_witness=recurrence,
                distinct_physical_releases=review_releases(releases) if releases else [],
                source_sha256={"qualification": digest(root / "qualification.json"),
                               "physical_tapes": digest(root / "physical_tapes.pt")},
                independently_recomputed=["Object position", "SO(3) rotation", "cohort denominators",
                                            "matched gradient signs and cosine", "repeat-noise filter"]
                + (["H4 maximum error over 42 Native MuJoCo hand landmarks"] if native_keypoints else []),
                review_limits=["The tape alone cannot certify the model implementation omitted future-state features",
                               "Physical optimizer and dataset budgets need all registered release directories"]
                + (["Native hand keypoints checked at H4 only"] if native_keypoints
                   else ["FK hand-point errors need a separate compiled-scene check"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qualification", type=Path, required=True)
    parser.add_argument("--evidence-split", choices=("qualification", "development"), default="qualification")
    parser.add_argument("--release", type=Path, action="append", default=[])
    parser.add_argument("--model", action="append")
    parser.add_argument("--contact-source", type=Path)
    parser.add_argument("--primary-checkpoint", type=Path, help="Independently replay frozen model with the real issued tape on CPU")
    parser.add_argument("--native-keypoints", action="store_true", help="Check all 42 native hand landmarks at every valid H4 endpoint")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    evidence = review(args.qualification, releases=args.release, model_names=args.model,
                      contact_source=args.contact_source, primary_checkpoint=args.primary_checkpoint,
                      evidence_split=args.evidence_split, native_keypoints=args.native_keypoints)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(evidence, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(evidence["status"], evidence["evidence_scope"], evidence["official_status"], evidence["primary"], flush=True)


if __name__ == "__main__":
    main()
