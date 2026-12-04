"""Audit and summarize Cube1 V1-E model qualification evidence offline.

Each --run directory contains manifest.json and <stage>_qualification.json.
The default also requires <stage>_predictions.pt and <stage>_gradients.pt.
Reports-only mode audits receipt invariants and leaves raw verification pending.
"""

import argparse
import ast
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
import shutil
import subprocess
from zipfile import ZipFile

from independent_review import (
    ARCHIVE, LIBRARY, PPO_DIGEST, REFERENCE_DIGEST, array, digest, gradient_evidence, prediction_evidence,
    read_json, read_trace, reference_object_poses, require, torch_arrays, trace_summary,
)


HORIZONS = (1, 4, 8)
CODECS = {"full": "Plain Delta", "structured": "Structured",
          "hybrid": "Hybrid Delta", "hybrid-structured": "Hybrid Structured"}
LIMITS = {1: (2., 2., 2.), 4: (5., 5., 4.), 8: (10., 10., 8.)}
TARGETS = ("object_position_mm", "object_rotation_deg", "keypoint_mm")
PREDICTORS = ("world_model", "persistence", "constant_velocity")
RESPONSES = ("object_position", "object_rotation")
GRADIENT_LIMITS = dict(minimum_responses=24, direction_agreement=.8, cosine_median=.7)
CASE_COUNTS = ("planned", "valid_complete_nonterminal", "controller_switch_or_curvature",
               "contact_region_change", "no_executed_action_excitation")
RESPONSE_COUNTS = ("eligible", "strong_response", "nonfinite_model_response", "compared")


def qualification_table(receipt):
    """Validate receipt invariants without relying on the training implementation."""
    prediction, gradient = receipt["prediction"], receipt["gradient"]
    require(prediction["split"] == "qualification" and prediction["same_reference_new_physics"],
            "Expected an independent physical qualification split")
    require("dynamic_contact_diagnostic" not in gradient, "Supplemental contact probes cannot qualify a model")
    require(gradient["thresholds"] == GRADIENT_LIMITS, "Gradient thresholds differ from the registered contract")
    frames = gradient["start_frames"]
    single_axes, mixed = gradient["single_axes"], gradient["multi_axis_directions"]
    require(single_axes == 52 and mixed == 8 and len(frames) == len(set(frames)) > 0,
            "Invalid physical action probe design")
    requested = prediction["requested_windows"]
    require(0 < prediction["distinct_episode_ids"] <= prediction["distinct_episode_cursor_pairs"] <= requested,
            "Invalid replay diversity denominators")
    rows = {}
    passing = []
    previous_windows = requested
    for horizon in HORIZONS:
        p = prediction["horizons"][str(horizon)]
        g = gradient["horizons"][str(horizon)]
        d = p["denominators"]
        require(0 <= d["all"] <= previous_windows and all(0 <= n <= d["all"] for n in d.values()),
                f"Invalid {horizon}-step prediction denominators")
        previous_windows = d["all"]
        require(d["static"] + d["dynamic"] == d["all"]
                and d["no_contact"] + d["single_hand"] + d["double_hand"] == d["all"],
                f"Incorrect {horizon}-step prediction group partition")
        require(p["thresholds"] == dict(zip(TARGETS, LIMITS[horizon], strict=True)),
                f"Unexpected {horizon}-step prediction thresholds")
        for predictor in PREDICTORS:
            for group, count in d.items():
                for field in TARGETS:
                    stat = p["predictors"][predictor][group][field]
                    require(0 <= stat["count"] <= count and stat["nonfinite"] == count - stat["count"]
                            and ((stat["p95"] is None) == (stat["count"] == 0)),
                            f"{horizon}/{predictor}/{group}/{field} has inconsistent denominator or P95")
                    require(stat["p95"] is None or (isfinite(stat["p95"]) and stat["p95"] >= 0),
                            f"{horizon}/{predictor}/{group}/{field} has invalid P95")
        all_metrics = {name: {field: p["predictors"][name]["all"][field] for field in TARGETS}
                       for name in PREDICTORS}
        p_ok = all(all_metrics["world_model"][field]["p95"] is not None
                   and all_metrics["world_model"][field]["p95"] <= limit
                   and all_metrics["world_model"][field]["nonfinite"] == 0
                   for field, limit in p["thresholds"].items())
        overall = g["overall"]
        axes = g["axes"]
        require(len(axes) == single_axes + mixed and len({row["name"] for row in axes}) == len(axes),
                f"{horizon}-step per-direction rows are incomplete")
        for index, axis in enumerate(axes):
            require(axis["planned"] == len(frames) and axis["axis"] == (index if index < single_axes else None),
                    f"{horizon}-step direction {index} has incorrect anchor count or identity")
        for name in CASE_COUNTS:
            require(overall[name] == sum(axis[name] for axis in axes), f"{horizon}-step {name} does not add up")
        for label in RESPONSES:
            for row in [overall, *axes]:
                response = row[label]
                require(0 <= response["compared"] <= response["strong_response"] <= response["eligible"]
                        <= row["valid_complete_nonterminal"] <= row["planned"],
                        f"{horizon}-step {label} contains invalid eligibility counts")
                require(response["strong_response"] == response["compared"] + response["nonfinite_model_response"],
                        f"{horizon}-step {label} has inconsistent finite response count")
                for key, minimum in (("direction_agreement", 0.), ("cosine_median", -1.000001)):
                    value = response[key]
                    require((value is None) == (response["compared"] == 0)
                            and (value is None or minimum <= value <= 1.000001),
                            f"{horizon}-step {label} has invalid {key}")
            for name in RESPONSE_COUNTS:
                require(overall[label][name] == sum(axis[label][name] for axis in axes),
                        f"{horizon}-step {label}/{name} does not add up")
        g_ok = all(overall[field]["compared"] >= GRADIENT_LIMITS["minimum_responses"]
                   and overall[field]["nonfinite_model_response"] == 0
                   and overall[field]["direction_agreement"] >= GRADIENT_LIMITS["direction_agreement"]
                   and overall[field]["cosine_median"] >= GRADIENT_LIMITS["cosine_median"] for field in RESPONSES)
        require(p_ok == p["pass"] and g_ok == g["pass"], f"{horizon}-step gate disagrees with its metrics")
        if p_ok and g_ok:
            passing.append(horizon)
        rows[str(horizon)] = dict(
            prediction_pass=p_ok, gradient_pass=g_ok, prediction_denominators=d,
            predictors=all_metrics, prediction_limits=p["thresholds"],
            gradient_case_counts={name: overall[name] for name in CASE_COUNTS},
            gradients={field: overall[field] for field in RESPONSES},
            gradient_directions_with_responses={field: sum(axis[field]["compared"] > 0 for axis in axes)
                                                for field in RESPONSES},
        )
    status = "PASS" if passing else "FAIL"
    qualified = max(passing, default=None)
    require((receipt["status"], receipt["qualified_horizon"], receipt["passing_horizons"])
            == (status, qualified, passing), "Qualification declaration disagrees with its horizon gates")
    return dict(status=status, qualified_horizon=qualified, passing_horizons=passing, horizons=rows,
                prediction_requested_windows=requested, prediction_distinct_episodes=prediction["distinct_episode_ids"],
                prediction_distinct_episode_cursor_pairs=prediction["distinct_episode_cursor_pairs"],
                prediction_seed=prediction.get("seed"), gradient_seed=gradient.get("seed"),
                gradient_epsilon_raw_action=gradient.get("epsilon_raw_action"),
                gradient_anchor_frames=frames, gradient_thresholds=GRADIENT_LIMITS,
                gradient_physical_transitions=gradient["physical_transitions"],
                gradient_physical_solver_substeps=gradient["physical_solver_substeps"])


def cohort_digest(arrays):
    hashed = sha256()
    for item in arrays:
        hashed.update(json.dumps((str(item.dtype), item.shape)).encode())
        hashed.update(item.tobytes(order="C"))
    return hashed.hexdigest()


def verify_raw(directory, stage, receipt, table):
    """Recompute Native geometry, finite differences and cohort cardinality on CPU."""
    import numpy as np
    from scipy.spatial.transform import Rotation
    import torch

    from independent_review import pose_rotation_vectors, state_object_rotation

    torch.set_num_threads(1)
    pred = torch_arrays(torch.load(directory / f"{stage}_predictions.pt", map_location="cpu", weights_only=True))
    grad = torch_arrays(torch.load(directory / f"{stage}_gradients.pt", map_location="cpu", weights_only=True))
    predict = prediction_evidence(pred, receipt["prediction"], np, Rotation)
    response = gradient_evidence(grad, receipt["gradient"], np, Rotation)
    require("prefix_steps" not in grad, "A supplemental contact trace was supplied for the formal gradient gate")
    anchors = np.stack((pred["episode_id"], pred["reference_cursor"]), axis=1)
    predicted_cohort = [pred[name] for name in ("input", "commands", "start_lane", "episode_id", "reference_cursor")]
    gt_cohort = [grad[name] for name in ("probe_direction_id", "start_frame", "directions",
                                         "states_center_repeat_plus_minus", "issued_command")]
    epsilon = receipt["gradient"]["epsilon_raw_action"]
    for index, horizon in enumerate(HORIZONS):
        key = str(horizon)
        step = pred["steps"][key]
        row = table["horizons"][key]
        predicted_cohort.append(step["measured"])
        predicted_cohort.extend(step["groups"][name] for name in sorted(step["groups"]))
        require(predict[key]["passed"] == row["prediction_pass"]
                and response["horizons"][key]["passed"] == row["gradient_pass"], "Raw arrays changed a gate")
        row["unique_prediction_windows"] = {
            name: dict(episode_cursor_pairs=len(np.unique(anchors[mask], axis=0)), episodes=len(np.unique(anchors[mask, 0])))
            for name, mask in step["groups"].items()
        }
        masks = grad["eligibility"][key]
        gt_cohort.extend(masks[name] for name in sorted(masks))
        eligible = np.stack(tuple(masks.values())).all(axis=0)
        branches = grad["states_center_repeat_plus_minus"][index]
        rotation = state_object_rotation(branches)
        physical_vectors = (
            (branches[:, 2, 116:119] - branches[:, 3, 116:119]) / (2. * epsilon),
            pose_rotation_vectors(rotation[:, 3], rotation[:, 2], np, Rotation) / (2. * epsilon),
        )
        noise_vectors = (
            branches[:, 1, 116:119] - branches[:, 0, 116:119],
            pose_rotation_vectors(rotation[:, 0], rotation[:, 1], np, Rotation),
        )
        floors = (.00005, np.deg2rad(.05))
        row["unique_gradient_anchors"] = {}
        for j, (name, truth, noise, floor) in enumerate(zip(RESPONSES, physical_vectors, noise_vectors, floors, strict=True)):
            strong = eligible & (epsilon * np.linalg.norm(truth, axis=-1) >= np.maximum(5 * np.linalg.norm(noise, axis=-1), floor))
            model = grad["model_derivative"][index, :, j * 3:(j + 1) * 3]
            compared = strong & np.isfinite(model).all(-1)
            require(int(compared.sum()) == row["gradients"][name]["compared"], f"{horizon}-step {name} raw response count differs")
            row["unique_gradient_anchors"][name] = dict(
                eligible=len(np.unique(grad["start_frame"][eligible])),
                strong=len(np.unique(grad["start_frame"][strong])),
                compared=len(np.unique(grad["start_frame"][compared])),
            )
    return dict(prediction_array_comparison="VERIFIED", gradient_array_comparison="VERIFIED",
                gradient_eligibility_reconstructed=response["eligibility_reconstructed"],
                prediction_cohort_sha256=cohort_digest(predicted_cohort),
                gradient_physical_cohort_sha256=cohort_digest(gt_cohort),
                gradient_raw_clock_counts=response["raw_clock_counts"],
                gradient_raw_max_differences=response["raw_max_differences"],
                scope="CPU recomputation from saved states, commands, physical probes and trainer-recorded model derivatives")


def file_record(path):
    return dict(present=True, bytes=path.stat().st_size, sha256=digest(path)) if path.is_file() else dict(present=False)


def require_array_shape(archive, field, expected):
    with archive.open(f"{field}.npy") as stream:
        require(stream.read(8) == b"\x93NUMPY\x01\x00", f"Unexpected renderer NPY format for {field}")
        size = int.from_bytes(stream.read(2), "little")
        actual = ast.literal_eval(stream.read(size).decode("latin-1").strip())["shape"]
    require(actual == expected, f"Renderer field {field} must be shaped {expected}")


def renderer_input(path, reference):
    if not path.is_file():
        return dict(ready=False, missing=[path.name])
    trace = read_trace(path)
    horizon = len(reference) - 1
    raw = trace_summary(trace, reference, horizon)
    rows = len(trace["frame_index"])
    require(raw["start_frame"] == 0, "Comparison renderer expects a frame-zero physical trace")
    with ZipFile(path) as archive:
        names = {member.removesuffix(".npy") for member in archive.namelist()}
        required = {"trace_reference_indices", "actual_finger_q", "actual_wrist_pose", "actual_object_pose",
                    "position_mm", "rotation_deg", "wrist_command_residual_mm"}
        if raw["observed"]:
            required.add("contact_fraction")
        missing = sorted(required - names)
        if not missing:
            require(array(archive, "trace_reference_indices") == list(range(horizon + 1)),
                    "Comparison renderer reference schedule differs from the matched protocol")
            shapes = dict(actual_finger_q=(rows, 40), actual_wrist_pose=(rows, 2, 7), actual_object_pose=(rows, 7),
                          position_mm=(rows,), rotation_deg=(rows,), wrist_command_residual_mm=(rows, 2))
            for field, shape in shapes.items():
                require_array_shape(archive, field, shape)
                flattened = array(archive, field, flatten=True)
                require(all(isfinite(x) for x in flattened), f"Invalid renderer field {field}")
            if raw["observed"]:
                require_array_shape(archive, "contact_fraction", (raw["observed"], 2, 6))
                contact = array(archive, "contact_fraction", flatten=True)
                require(all(0 <= x <= 1 for x in contact), "Invalid physical contact fractions for the renderer")
    return dict(ready=not missing, missing=missing, observed_intervals=raw["observed"],
                scheduled_intervals=horizon, completed=raw["completed"], tracking_pass=raw["passed"],
                gravity_vector_m_s2=raw["gravity_vector_m_s2"], stats=raw["metrics"], **file_record(path))


def media_record(path, horizon):
    record = file_record(path)
    if not record["present"]:
        return record
    binary = shutil.which("ffprobe")
    if binary is None:
        return record | dict(metadata_verified=False, reason="ffprobe is unavailable")
    process = subprocess.run([binary, "-v", "error", "-select_streams", "v:0", "-show_entries",
                              "stream=codec_name,width,height,avg_frame_rate,nb_frames:format=duration",
                              "-of", "json", str(path)], capture_output=True, text=True, timeout=15)
    require(process.returncode == 0, f"Invalid comparison MP4 {path.name}: {process.stderr.strip()}")
    metadata = json.loads(process.stdout)
    require(len(metadata["streams"]) == 1, "Comparison MP4 has no readable video stream")
    stream = metadata["streams"][0]
    duration = float(metadata["format"]["duration"])
    require(stream["width"] > 0 and stream["height"] > 0 and isclose(duration, horizon * .02, abs_tol=.05),
            "Comparison MP4 dimensions or scheduled duration differ")
    if stream.get("nb_frames", "N/A") != "N/A":
        require(int(stream["nb_frames"]) == horizon, "Comparison MP4 frame count differs")
    return record | dict(metadata_verified=True, duration_seconds=duration, video=stream)


def renderer_status(directory, relative, reference):
    candidate = renderer_input(directory / "native_full_actor.npz", reference)
    report_path = directory / "evaluation.json"
    report_file = file_record(report_path)
    if report_file["present"]:
        report = read_json(report_path)
        require(report["gravity_g"] == 1. and report["backend"] == "Native MuJoCo"
                and report["reference_sha256"] == REFERENCE_DIGEST, "Comparison report has unmatched physical lineage")
        if candidate.get("present"):
            require((candidate["observed_intervals"], candidate["completed"], candidate["tracking_pass"])
                    == (report["full"]["observed_control_intervals"], report["full"]["complete"],
                        report["full"]["tracking_gate_pass"]), "Renderer trace differs from the physical report")
    return dict(relative_directory=relative.as_posix(), candidate=candidate, evaluation_report=report_file,
                output=media_record(directory / "reference_ppo6000_supermimic.mp4", len(reference) - 1),
                note="The scheduled video can include explicitly labeled unobserved intervals")


def summarize(directory, stage, evaluation_path, reference, reports_only):
    manifest_path, receipt_path = directory / "manifest.json", directory / f"{stage}_qualification.json"
    manifest, receipt = read_json(manifest_path), read_json(receipt_path)
    identity = manifest["identity"]
    codec = identity["learned_codec"]
    require(codec in CODECS and identity["reference_sha256"] == REFERENCE_DIGEST
            and identity["teacher_sha256"] == PPO_DIGEST and identity["training_gravity"] == 1.
            and identity["control_substeps"] == 10 and identity["dynamics"] == "cube1-v1e-issued-command-168d",
            "Run manifest differs from the frozen Cube1 benchmark")
    gravity = identity["physics_context"][:3]
    require(all(isclose(value, expected, abs_tol=1e-6) for value, expected in zip(gravity, (0., 0., -9.81), strict=True)),
            "Run reports incompatible gravity")
    qualification = qualification_table(receipt)
    evidence = {path.name: file_record(path) for path in (manifest_path, receipt_path,
                 directory / f"{stage}_predictions.pt", directory / f"{stage}_gradients.pt",
                 directory / "model_wm.json", directory / "model_wm.pt", directory / "metrics.jsonl")}
    raw = dict(prediction_array_comparison="NOT_PERFORMED", gradient_array_comparison="NOT_PERFORMED",
               reason="Reports-only mode checks reported counts and provenance without reopening raw tensors")
    if not reports_only:
        raw = verify_raw(directory, stage, receipt, qualification)
    result = dict(run=str(directory), variant=CODECS[codec], codec=codec, stage=stage, files=evidence,
                  runtime=dict(seed=manifest["seed"], source_commit=manifest["code_commit"], source_dirty=manifest["source_dirty"],
                               execution=manifest.get("execution"), learner=manifest.get("engine"),
                               physical_identity=identity, replay_source_identity=manifest.get("replay_source_identity"),
                               replay_source_manifest_sha256=manifest.get("replay_source_manifest_sha256"),
                               restored_checkpoint_sha256=manifest.get("restored_checkpoint_sha256")),
                  qualification=qualification, recomputation=raw,
                  renderer=renderer_status(directory / evaluation_path, evaluation_path, reference))
    if evidence["model_wm.json"]["present"]:
        checkpoint = read_json(directory / "model_wm.json")
        require(checkpoint["identity"] == identity, "WM checkpoint sidecar and physical run manifest disagree")
        if evidence["model_wm.pt"]["present"]:
            require(evidence["model_wm.pt"]["sha256"] == checkpoint["checkpoint_sha256"], "WM checkpoint hash differs")
        result["runtime"]["checkpoint_reported_sha256"] = checkpoint["checkpoint_sha256"]
    optimizer_rows = None
    if evidence["metrics.jsonl"]["present"]:
        with (directory / "metrics.jsonl").open(encoding="utf-8") as stream:
            optimizer_rows = sum(json.loads(line)["phase"] == "actor_critic" for line in stream if line.strip())
    summary_path = directory / "summary.json"
    if summary_path.is_file():
        summary = read_json(summary_path)
        counts = summary["accounting"]
        require(summary["qualification"]["qualified_horizon"] == qualification["qualified_horizon"] or stage != "initial",
                "Campaign summary and qualification receipt disagree")
        if summary["qualification"]["qualified_horizon"] is None:
            require(not summary["actor_started"] and summary["selected_policy"] == "warm_start"
                    and not optimizer_rows,
                    "A failed gate was promoted into the formal actor path")
        if optimizer_rows is not None and not manifest.get("restored_checkpoint_sha256"):
            require(counts["actor_updates"] == optimizer_rows, "Formal optimizer log and actor update accounting differ")
        result["runtime"]["campaign"] = dict(
            file=file_record(summary_path), status=summary["status"], selected_policy=summary["selected_policy"],
            actor_started=summary["actor_started"], formal_actor_critic_log_rows=optimizer_rows,
            reported_counts={field: counts.get(field) for field in (
                "initial_physical_transitions", "paired_physical_transitions", "online_physical_transitions",
                "physical_solver_substeps", "wm_training_samples", "wm_batches", "actor_updates",
                "imagined_transitions", "qualification_physical_transitions")},
            provenance="These are recorded counters; this collector does not test policy learning",
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--library", type=Path, default=LIBRARY)
    parser.add_argument("--baseline", type=Path, default=ARCHIVE)
    parser.add_argument("--evaluation-relative", type=Path, default=Path("warm_start"))
    parser.add_argument("--stage", default="initial")
    parser.add_argument("--reports-only", action="store_true")
    args = parser.parse_args()
    require(not args.evaluation_relative.is_absolute() and ".." not in args.evaluation_relative.parts,
            "Evaluation path must be relative to each run")
    require(args.stage and args.stage.strip().replace("_", "").replace("-", "").isalnum(),
            "Stage must be an artifact name prefix")
    reference = reference_object_poses(args.library)
    baseline = renderer_input(args.baseline / "native_full_ppo.npz", reference)
    runs = [summarize(run, args.stage, args.evaluation_relative, reference, args.reports_only) for run in args.run]
    cohorts = {}
    for kind, key in (("prediction", "prediction_cohort_sha256"), ("gradient_physics", "gradient_physical_cohort_sha256")):
        hashes = [entry["recomputation"].get(key) for entry in runs]
        cohorts[kind] = (len(set(hashes)) == 1) if len(runs) >= 2 and all(hashes) else None
    print(json.dumps(dict(schema=1, reference_sha256=REFERENCE_DIGEST, baseline_renderer_input=baseline,
                          matched_bitwise_raw_cohorts=cohorts, runs=runs,
                          denominator_scope=dict(prediction="replay windows sampled with replacement; distinct pairs and episodes are reported separately",
                                                 gradient="direction-by-anchor probes; eligibility, physical response strength and finite model response have separate counts"),
                          interpretation="World-model and rendering evidence do not establish policy learning."),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
