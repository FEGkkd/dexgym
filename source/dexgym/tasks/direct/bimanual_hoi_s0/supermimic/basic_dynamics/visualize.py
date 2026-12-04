"""Export and render matched measured-versus-model Cube1 trajectories."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess

import numpy as np


CONTROL_DT = .02
EVENTS = ("approach", "stable_left", "stable_right", "bilateral", "static_hold", "translation",
          "rotation", "sliding", "recontact", "release", "establishment", "no_contact")
CATEGORIES = ("left_only_push", "right_only_push", "bilateral_grasp", "bilateral_rotation",
              "finger_dominant_motion", "sliding", "establishment", "release")
STATE_WIDTH = 134
ISSUED_WIDTH = 64


def _hash(path):
    with Path(path).open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def _json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return dict(archive)


def rotation_error_deg(actual, predicted):
    """SO(3) geodesic angle from packed row-major rotation matrices."""
    left = actual.reshape(*actual.shape[:-1], 3, 3).astype(np.float64)
    right = predicted.reshape(*predicted.shape[:-1], 3, 3).astype(np.float64)
    relative = left @ right.swapaxes(-1, -2)
    sine = .5 * np.linalg.norm(np.stack((relative[..., 2, 1] - relative[..., 1, 2],
                                       relative[..., 0, 2] - relative[..., 2, 0],
                                       relative[..., 1, 0] - relative[..., 0, 1]), axis=-1), axis=-1)
    cosine = np.clip((np.trace(relative, axis1=-2, axis2=-1) - 1.) * .5, -1., 1.)
    return np.rad2deg(np.arctan2(sine, cosine))


def validate_trace(data):
    actual, forecast, mask = data["actual_state"], data["predicted_state"], data["valid_mask"]
    if (actual.ndim != 3 or actual.shape != forecast.shape or actual.shape[-1] != STATE_WIDTH
            or actual.shape[1] < 5 or mask.shape != (actual.shape[0], actual.shape[1] - 1) or mask.dtype.kind != "b"):
        raise ValueError("Expected source/prediction states of shape B×(H+1)×134 and a real B×H valid mask")
    if not len(actual) or not np.isfinite(actual[:, 0]).all() or not np.array_equal(actual[:, 0], forecast[:, 0]):
        raise ValueError("Each World Model trajectory must start from the same finite measured state")
    n, ticks = mask.shape
    expected = dict(issued_command=(n, ticks, ISSUED_WIDTH), contact_mode=(n, ticks), contact_events=(n, ticks),
                    contact_label_valid=(n, ticks), episode_id=(n,), start_id=(n,), cursor=(n,), run_id=(n,))
    for name, shape in expected.items():
        if data[name].shape != shape:
            raise ValueError(f"{name}: expected {shape}, observed {data[name].shape}")
    if (not np.isfinite(actual[:, 1:][mask]).all() or not np.isfinite(data["issued_command"][mask]).all()
            or np.any(mask[:, 1:] & ~mask[:, :-1]) or not mask.any()
            or np.any((data["contact_mode"][mask] < 0) | (data["contact_mode"][mask] > 3))):
        raise ValueError("Measured data must have finite, contiguous, correctly labelled solved prefixes")
    identity = np.column_stack((data["run_id"], data["episode_id"], data["start_id"]))
    if len(np.unique(identity, axis=0)) != n:
        raise ValueError("Duplicate physical source traces")
    if "predicted_issued_command" in data and not np.array_equal(
            data["predicted_issued_command"][mask], data["issued_command"][mask]):
        raise ValueError("Measured and predicted worlds used different issued commands")
    if "reference_cursor" in data:
        expected_cursor = data["cursor"][:, None] + np.arange(ticks)
        if not np.array_equal(data["reference_cursor"][mask], expected_cursor[mask]):
            raise ValueError("Measured windows cross a reset or have discontinuous reference cursors")
    if "window_episode_id" in data and not np.array_equal(
            data["window_episode_id"][mask], np.broadcast_to(data["episode_id"][:, None], mask.shape)[mask]):
        raise ValueError("Measured windows cross a source episode boundary")
    return n, ticks


def _event(data, name):
    bit = EVENTS.index(name)
    return ((data["contact_events"].astype(np.int64) >> bit) & 1).astype(bool)


def pose_errors(data):
    actual, forecast = (data[name] for name in ("actual_state", "predicted_state"))
    result = {
        "object_position_mm": np.linalg.norm(actual[..., 116:119] - forecast[..., 116:119], axis=-1) * 1000.,
        "object_rotation_deg": rotation_error_deg(actual[..., 119:128], forecast[..., 119:128]),
        "object_linear_velocity_m_s": np.linalg.norm(actual[..., 128:131] - forecast[..., 128:131], axis=-1),
        "object_angular_velocity_rad_s": np.linalg.norm(actual[..., 131:134] - forecast[..., 131:134], axis=-1),
        "finger_position_rmse_rad": np.sqrt(np.mean(np.square(actual[..., :40] - forecast[..., :40]), axis=-1)),
        "finger_velocity_rmse_rad_s": np.sqrt(np.mean(np.square(actual[..., 40:80] - forecast[..., 40:80]), axis=-1)),
    }
    if "keypoint_mm" in data:
        result["hand_keypoint_max_mm"] = data["keypoint_mm"]
    return result


def _rank(index, data, score):
    return (float(score[index]), int(data["run_id"][index]), int(data["episode_id"][index]), int(data["start_id"][index]))


def select_cases(data):
    """Use fixed mode rules and ranks, including both passing and failing H4 trajectories."""
    validate_trace(data)
    errors = pose_errors(data)
    score = np.maximum(errors["object_position_mm"][:, 4] / 5., errors["object_rotation_deg"][:, 4] / 5.)
    if "keypoint_mm" in data:
        score = np.maximum(score, data["keypoint_mm"][:, 4] / 4.)
    eligible = data["valid_mask"][:, 3]
    contact = data["contact_label_valid"] & data["valid_mask"]
    mode = data["contact_mode"]
    rotation, translation = _event(data, "rotation"), _event(data, "translation")
    motion = rotation | translation
    command = data["issued_command"]
    finger = np.max(np.abs(np.diff(command[..., :40], axis=1)), axis=-1)
    wrist = np.linalg.norm(np.diff(command[..., 40:46], axis=1).reshape(len(command), -1, 2, 3), axis=-1).max(-1)
    angular = rotation_error_deg(command[:, 1:, 46:].reshape(len(command), -1, 2, 9),
                                 command[:, :-1, 46:].reshape(len(command), -1, 2, 9)).max(-1)
    finger_dominant = np.zeros_like(contact)
    finger_dominant[:, 1:] = ((finger >= .03) & (wrist <= .002) & (angular <= 1.) & (mode[:, 1:] > 0)
                              & motion[:, 1:] & contact[:, :-1])
    detected = {
        "left_only_push": (mode == 1) & motion, "right_only_push": (mode == 2) & motion,
        "bilateral_grasp": (mode == 3) & _event(data, "static_hold"),
        "bilateral_rotation": (mode == 3) & rotation, "finger_dominant_motion": finger_dominant,
        "sliding": _event(data, "sliding"), "establishment": _event(data, "establishment"),
        "release": _event(data, "release"),
    }
    cases, missing, counts = [], [], {}
    used = set()
    for category in CATEGORIES:
        event = detected[category] & contact
        available = np.flatnonzero(event.any(axis=1) & eligible & np.isfinite(score))
        counts[category] = int(len(available))
        if not len(available):
            missing.append(category)
            continue
        ranked = sorted(available, key=lambda index: _rank(index, data, score))
        center = len(ranked) // 2
        # Rank by distance to the median; avoid duplicate physical episodes if possible.
        ranked = [ranked[index] for index in sorted(range(len(ranked)), key=lambda index: (abs(index - center), index))]
        index = next((index for index in ranked if (data["run_id"][index], data["episode_id"][index]) not in used), ranked[0])
        used.add((data["run_id"][index], data["episode_id"][index]))
        cases.append((category, int(index), int(np.flatnonzero(event[index])[0]) + 1))
    passing = np.flatnonzero(eligible & np.isfinite(score) & (score <= 1.))
    failed = np.flatnonzero(eligible & (~np.isfinite(score) | (score > 1.)))
    if len(passing):
        ranked = sorted(passing, key=lambda index: _rank(index, data, score))
        cases.append(("within_h4_limits", int(ranked[len(ranked) // 2]), 4))
    else:
        missing.append("within_h4_limits")
    if len(failed):
        rank_score = np.where(np.isfinite(score), score, np.inf)
        index = max(failed, key=lambda index: _rank(index, data, rank_score))
        cases.append(("worst_h4_failure", int(index), 4))
    else:
        missing.append("worst_h4_failure")
    return cases, dict(source_windows=len(eligible), eligible_h4=int(eligible.sum()), observed_h4_passing=len(passing),
                       observed_h4_failed=len(failed), event_window_counts=counts, missing_categories=missing,
                       selection_rule="Mode median H4 score, prefer distinct physical episodes. Add median pass and actual worst failure.",
                       score_fields=["object_position_mm/5", "object_rotation_deg/5"] +
                       (["keypoint_mm/4"] if "keypoint_mm" in data else []))


def _cause_table(errors, row, length):
    score_fields = {
        "object_position_mm": 5., "object_rotation_deg": 5., "object_linear_velocity_m_s": .1,
        "object_angular_velocity_rad_s": 1., "finger_position_rmse_rad": .05, "finger_velocity_rmse_rad_s": 1.,
    }
    fields = {}
    if "hand_keypoint_max_mm" in errors:
        score_fields["hand_keypoint_max_mm"] = 4.
    for metric, scale in score_fields.items():
        value = errors[metric][row, 1:length + 1]
        hit = np.flatnonzero(np.isfinite(value) & (value > scale))
        fields[metric] = dict(display_threshold=scale,
                              first_threshold_crossing_ms=int((hit[0] + 1) * 20) if len(hit) else None,
                              values=[float(item) if np.isfinite(item) else None for item in value])
    return fields


def export_trace(model, dataset, *, horizon=16, windows=3072, seed=5831, provenance=None):
    """Recompute the model from one true initial state and actual issued controls only."""
    import torch

    if dataset.split != "qualification" or horizon not in (4, 8, 16, 32) or windows < 24:
        raise ValueError("Visualization source must be the independent physical split")
    data = dataset.fixed_windows(windows, horizon, seed)
    predictions = []
    model.eval()
    with torch.no_grad():
        for group in torch.arange(len(data["x"])).split(128):
            current, aux = data["x"][group, 0], data["aux"][group, 0]
            states = [current]
            for tick in range(horizon):
                used = data["mask"][group, tick]
                command = torch.where(used[:, None], data["u"][group, tick], torch.cat((current[:, :40], aux), -1))
                following = model(current, command, aux, data["sim"][group])
                current = torch.where(used[:, None], following, current)
                aux = command[:, 40:]
                states.append(current)
            predictions.append(torch.stack(states, 1).cpu())
        measured = torch.cat((data["x"][:, :1], data["x1"]), 1).cpu().numpy()
        result = dict(actual_state=measured, predicted_state=torch.cat(predictions).numpy(),
                      issued_command=data["u"].cpu().numpy(), valid_mask=data["mask"].cpu().numpy(),
                      cursor=data["cursor"][:, 0].cpu().numpy(), start_id=data["start_id"].cpu().numpy(),
                      episode_id=data["episode_id"][:, 0].cpu().numpy(), run_id=data["run_id"].cpu().numpy(),
                      contact_mode=data["contact_mode"].cpu().numpy(), contact_label_valid=data["contact_label_valid"].cpu().numpy(),
                      contact_events=data["contact_events"].cpu().numpy(), reference_cursor=data["cursor"].cpu().numpy(),
                      window_episode_id=data["episode_id"].cpu().numpy(), selection_seed=np.asarray(seed))
        if provenance:
            result.update({key: np.asarray(value) for key, value in provenance.items()})
    validate_trace(result)
    return result


def _from_qualification(directory, selected=None):
    """Reuse the evaluator's locked physical cohort and exact archived predictions."""
    import torch

    directory = Path(directory)
    report_path = directory / "qualification.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report["split"] != "qualification" or report["policy_updates"] or report["critic_updates"]:
        raise ValueError("Visualization requires a no-learning independent qualification result")
    name = report["primary"] if selected is None else selected
    if report["models"][name]["status"] != "COMPARED":
        raise ValueError("No measured comparison is available for that registered model")
    physical_path, state_path = directory / "physical_tapes.pt", directory / "predictions" / f"{name}.pt"
    tape = torch.load(physical_path, map_location="cpu", weights_only=True)["continuous"]
    prediction = torch.load(state_path, map_location="cpu", weights_only=True)["continuous"]
    initial = tape["initial"][:, None]
    result = dict(actual_state=torch.cat((initial, tape["measured"]), 1).numpy(),
                  predicted_state=torch.cat((initial, prediction), 1).numpy(), issued_command=tape["issued"].numpy(),
                  valid_mask=tape["mask"].numpy(), cursor=tape["cursor"][:, 0].numpy(), start_id=tape["start_id"].numpy(),
                  episode_id=tape["episode_id"][:, 0].numpy(), run_id=tape["run_id"].numpy(),
                  contact_mode=tape["contact_mode"].numpy(), contact_label_valid=tape["contact_label_valid"].numpy(),
                  contact_events=tape["contact_events"].numpy(), reference_cursor=tape["cursor"].numpy(),
                  window_episode_id=tape["episode_id"].numpy(), trace_split=np.asarray("qualification"),
                  physical_tape_sha256=np.asarray(_hash(physical_path)), prediction_sha256=np.asarray(_hash(state_path)),
                  report_sha256=np.asarray(_hash(report_path)), qualified_model_name=np.asarray(name))
    validate_trace(result)
    return result


def _hand_errors(data, model):
    import torch

    from ..geometry import HandObjectGeometry
    from .world_model import _keypoints

    geometry = HandObjectGeometry(model).eval()
    mask = np.c_[np.ones(len(data["valid_mask"]), dtype=bool), data["valid_mask"]]
    valid = mask & np.isfinite(data["predicted_state"]).all(-1)
    actual, predicted = (torch.from_numpy(data[key][valid]).float() for key in ("actual_state", "predicted_state"))
    values = []
    with torch.no_grad():
        for real, expected in zip(actual.split(1024), predicted.split(1024), strict=True):
            delta = _keypoints(geometry, real) - _keypoints(geometry, expected)
            values.append(delta.norm(dim=-1).flatten(1).amax(-1) * 1000)
    scores = np.full(mask.shape, np.nan, dtype=np.float32)
    scores[valid] = torch.cat(values).numpy()
    data["keypoint_mm"] = scores


def _qposes(state):
    from scipy.spatial.transform import Rotation

    wrist = state[:, 86:104].reshape(-1, 2, 3, 3).copy()
    obj = state[:, 119:128].reshape(-1, 3, 3).copy()
    valid = np.isfinite(state).all(axis=-1)
    for rotation in (wrist, obj):
        regular = np.where(valid.reshape((len(state),) + (1,) * (rotation.ndim - 1)), rotation, np.eye(3))
        determinant = np.linalg.det(regular).reshape(len(state), -1)
        valid &= (determinant > 0).all(-1)
    wrist[~valid], obj[~valid] = np.eye(3), np.eye(3)
    return dict(actual_finger_q=state[:, :40],
                actual_wrist_pose=np.concatenate((state[:, 80:86].reshape(-1, 2, 3),
                                                   Rotation.from_matrix(wrist.reshape(-1, 3, 3)).as_quat().reshape(-1, 2, 4)), -1),
                actual_object_pose=np.concatenate((state[:, 116:119], Rotation.from_matrix(obj).as_quat()), -1),
                valid_geometry=valid)


def _label(rgb, title, lines, *, color):
    from PIL import Image, ImageDraw

    out = Image.fromarray(rgb)
    draw = ImageDraw.Draw(out)
    draw.rectangle((0, 0, rgb.shape[1], 28 + 19 * len(lines)), fill="#0d1925")
    draw.text((12, 6), title, fill=color)
    for i, line in enumerate(lines):
        draw.text((12, 25 + 18 * i), line, fill="#e3eef6")
    return np.asarray(out)


def render(data, output, model):
    from ...ppo_render import HEIGHT, WIDTH, MovieRenderer, ffmpeg_path

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if "render_case_rows" in data:
        validate_trace(data)
        cases = [(str(label), int(row), int(tick)) for label, row, tick in zip(
            data["case_label"], data["render_case_rows"], data["event_tick"], strict=True)]
        if any(not 0 <= row < len(data["actual_state"]) or not 0 <= tick <= int(data["valid_mask"][row].sum())
               for _, row, tick in cases):
            raise ValueError("Selected render case lies outside the measured trace")
        selection = json.loads(str(data["original_selection"]))
    else:
        cases, selection = select_cases(data)
    if not cases:
        raise ValueError("No representative four-control traces can be rendered")
    ids = list(dict.fromkeys(item[1] for item in cases))
    payload = {key: value[ids] if value.ndim > 0 and len(value) == len(data["actual_state"]) else value
               for key, value in data.items() if key not in ("case_label", "render_case_rows", "event_tick", "original_selection")}
    locations = {global_row: output_row for output_row, global_row in enumerate(ids)}
    payload.update(case_label=np.asarray([item[0] for item in cases]), event_tick=np.asarray([item[2] for item in cases]),
                   render_case_rows=np.asarray([locations[item[1]] for item in cases]),
                   original_selection=np.asarray(json.dumps(selection, sort_keys=True)))
    destination = output / "actual_vs_predicted_trace.npz"
    # One physical source can represent multiple modes; case labels retain that identity.
    np.savez_compressed(destination, **payload)
    errors = pose_errors(data)
    report_rows = []
    path = output / "actual_vs_predicted.mp4"
    rate = 12
    args = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{2 * WIDTH}x{HEIGHT}", "-framerate", str(rate), "-i", "-", "-an", "-c:v", "libx264",
            "-threads", "2", "-pix_fmt", "yuv420p", "-metadata", "title=V1-E.3 measured and predicted Cube1", str(path)]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as ffmpeg:
        try:
            for category, row, event in cases:
                count = int(data["valid_mask"][row].sum())
                actual, predicted = (data[key][row, :count + 1] for key in ("actual_state", "predicted_state"))
                observed, imagined = _qposes(actual), _qposes(predicted)
                if not observed["valid_geometry"].all():
                    raise ValueError("Registered measured motion contains invalid drawing geometry")
                renderer = MovieRenderer(model, actual[0, 116:119])
                try:
                    for tick in range(count + 1):
                        labels = []
                        if tick and data["contact_label_valid"][row, tick - 1]:
                            mode = ("none", "left", "right", "both")[data["contact_mode"][row, tick - 1]]
                            code = int(data["contact_events"][row, tick - 1])
                            labels = [name for bit, name in enumerate(EVENTS) if code & (1 << bit)]
                            evidence = f"Measured load mode {mode} | {', '.join(labels)}"
                        else:
                            evidence = "Shared measured initial state" if tick == 0 else "No audited contact label"
                        title = f"{category.replace('_', ' ')} | Warp physical endpoints"
                        details = [f"Run {data['run_id'][row]} / episode {data['episode_id'][row]}",
                                   f"Reference {data['cursor'][row] + tick} | {20 * tick} ms | slow playback", evidence]
                        lhs = _label(renderer.draw(observed, tick), title, details, color="#82e1df")
                        position = errors["object_position_mm"][row, tick]
                        rotation = errors["object_rotation_deg"][row, tick]
                        finite = imagined["valid_geometry"][tick]
                        picture = renderer.draw(imagined, tick) if finite else np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
                        difference = f"Pose error {position:.2f} mm / {rotation:.2f} deg" if finite else "Prediction diverged"
                        rhs = _label(picture, "Recursive World Model | identical issued command tape",
                                     [f"{20 * tick} ms | H{tick}", difference,
                                      "One measured initialization" if tick == 0 else "No physical correction fed to model"],
                                     color="#ffc18c")
                        frame = np.ascontiguousarray(np.concatenate((lhs, rhs), axis=1)).tobytes()
                        repeat = 5 if tick == 0 else 3 if tick in (1, 2, 4, 8, 16, event) else 1
                        for _ in range(repeat):
                            ffmpeg.stdin.write(frame)
                finally:
                    renderer.close()
                report_rows.append(dict(label=category, run_id=int(data["run_id"][row]),
                                        original_episode_id=int(data["episode_id"][row]),
                                        start_id=int(data["start_id"][row]), source_cursor=int(data["cursor"][row]),
                                        observed_controls=count, highlighted_step=event,
                                        measured_contact_mode=data["contact_mode"][row, :count].tolist(),
                                        measured_contact_events=data["contact_events"][row, :count].tolist(),
                                        discrepancies=_cause_table(errors, row, count)))
        finally:
            ffmpeg.stdin.close()
        if ffmpeg.wait() != 0:
            raise RuntimeError("FFmpeg could not encode matched physical and model motion")
    receipt = dict(status="COMPLETE" if not selection["missing_categories"] else "PARTIAL", selection=selection,
                   cases=report_rows, control_dt_s=CONTROL_DT, display_fps=rate, trace_sha256=_hash(destination),
                   movie_sha256=_hash(path), model_does_not_modify_policy=True,
                   labels_are_measured=True,
                   finger_case_definition="Finger command change >=0.03 rad; wrist position <=2 mm and orientation <=1 deg;"
                   " measured hand/object contact and object motion. This is an operational selection proxy.",
                   failure_measure="Earliest threshold crossings identify co-occurring errors. They do not isolate causation.")
    _json(output / "visualization_manifest.json", receipt)
    return receipt


def main():
    from ...assets import load_object_asset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, help="Packed actual/predicted NPZ with source identities")
    parser.add_argument("--qualification", type=Path, help="Exact independent evaluator output directory")
    parser.add_argument("--model-name", help="Override the registered primary model for the video")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--qualification-data", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--windows", type=int, default=3072)
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument("--seed", type=int, default=5831)
    parser.add_argument("--save-full-cohort", action="store_true")
    args = parser.parse_args()
    if sum(bool(value) for value in (args.trace, args.qualification, args.checkpoint)) != 1 or (
            args.checkpoint and not args.qualification_data) or (args.model_name and not args.qualification):
        parser.error("Provide a --trace, --qualification, or --checkpoint paired with --qualification-data")
    asset = load_object_asset("cube1")
    native_model = asset.load_model()
    if args.trace:
        trace = _load_npz(args.trace)
    elif args.qualification:
        trace = _from_qualification(args.qualification, args.model_name)
    else:
        from ...assets.build_assets import _assemble
        from .dataset import ReplayDataset
        from .train import load_world_model

        source = ReplayDataset(args.qualification_data, "qualification", "cpu")
        scene_xml, _ = _assemble(ground=False)
        scene_sha = sha256(scene_xml.encode()).hexdigest()
        if any(item["scene_sha256"] != scene_sha for item in source.receipts):
            raise ValueError("World Model visuals require the exact measured physical asset")
        learned, checkpoint = load_world_model(args.checkpoint, native_model, "cpu")
        trace = export_trace(learned, source, horizon=args.horizon, windows=args.windows, seed=args.seed,
                             provenance=dict(checkpoint_sha256=_hash(args.checkpoint), checkpoint_update=checkpoint["update"],
                                             reference_sha256=source.receipts[0]["reference_sha256"], scene_sha256=scene_sha,
                                             manifest_sha256s=[item["manifest_sha256"] for item in source.receipts]))
    args.output.mkdir(parents=True, exist_ok=True)
    if "keypoint_mm" not in trace:
        _hand_errors(trace, native_model)
    if args.save_full_cohort:
        np.savez_compressed(args.output / "visualization_cohort_trace.npz", **trace)
    report = render(trace, args.output, native_model)
    print(json.dumps(dict(status=report["status"], source_windows=report["selection"]["source_windows"],
                          rendered_cases=len(report["cases"]))))


if __name__ == "__main__":
    main()
