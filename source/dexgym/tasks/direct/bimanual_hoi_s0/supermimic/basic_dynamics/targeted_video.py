"""Four aligned MuJoCo views and angular velocity on the exact locked issued-command tape."""

from itertools import chain
import json
import subprocess

import numpy as np

from .targeted_evaluation import POSE_LIMITS, _clip_indices, _errors, _np_dict, _read, digest, physical_groups, read_json
from .visualize import _label, _qposes


DISPLAY = {"d0_14k": "D0-14k", "d0_40k": "D0-40k", "e4a": "E4-A", "e4b": "E4-B", "e4c": "E4-C", "e4d": "E4-D",
           "locked": "E4 locked"}
MODE = ("none", "left", "right", "both")
TIME_MS = 20
H = 4
MAX_CONTROLS = 12
PLAYBACK_FPS = 12


def select_cases(tape, winner, any_prediction_failure):
    groups, source = physical_groups(tape, H)
    if source != "measured_solver_endpoint":
        raise ValueError("Movie categories require measured tenth-solve contact labels")
    valid = groups["all"]
    object_speed = np.linalg.norm(tape["measured"][:, :H, 128:131], axis=-1)
    angular_speed = np.linalg.norm(tape["measured"][:, :H, 131:134], axis=-1)
    bilateral_turn = ((tape["end_contact_mode"][:, :H] == 3) & tape["contact_label_valid"][:, :H] & (angular_speed >= .5))
    error = _errors(tape["measured"][:, H - 1], winner[:, H - 1])
    position = error["object_position_mm"] / POSE_LIMITS[H][0]
    rotation = error["object_rotation_deg"] / POSE_LIMITS[H][1]
    normalized = np.maximum(position, rotation)
    failure = any_prediction_failure | ~np.isfinite(normalized) | (normalized > 1.)
    last_mode = tape["end_contact_mode"][:, :H]
    previous_mode = np.column_stack((tape["current_contact_mode"][:, 0], last_mode[:, :-1]))
    masks = {
        "right_contact_establishment": groups["right_onset_first"],
        "right_stable_push": groups["right_stable"] & (object_speed >= .02).any(1),
        "bilateral_rotation": valid & bilateral_turn.any(1),
        "inter_hand_load_transfer": groups["load_transfer"],
        "contact_switch_failure": groups["contact_switch"] & failure,
    }
    events = {
        "right_contact_establishment": np.ones(len(valid), dtype=np.int32),
        "right_stable_push": (object_speed >= .02).argmax(1) + 1,
        "bilateral_rotation": bilateral_turn.argmax(1) + 1,
        "inter_hand_load_transfer": (last_mode == last_mode[:, -1:]).argmax(1) + 1,
        "contact_switch_failure": (last_mode != previous_mode).argmax(1) + 1,
    }
    counts, cases = {}, []
    for name, mask in masks.items():
        rows = _clip_indices(mask, tape)
        counts[name] = int(len(rows))
        if not len(rows):
            continue
        if name == "contact_switch_failure":
            # The worst winning-model error takes priority, with any other divergent model as a tie-breaker.
            severity = np.where(np.isfinite(normalized[rows]), normalized[rows], np.inf)
            order = np.lexsort((rows, ~any_prediction_failure[rows], -severity))
            row = rows[order[0]]
        else:
            qualified = rows[np.isfinite(normalized[rows]) & ~failure[rows]]
            if not len(qualified):
                qualified = rows
            severity = np.where(np.isfinite(normalized[qualified]), normalized[qualified], np.inf)
            order = np.lexsort((qualified, severity))
            row = qualified[order[(len(order) - 1) // 2]]
        cases.append((name, int(row), int(events[name][row])))
    return cases, counts


def _omega_panel(states, tick, event, width, height):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    plot = Figure(figsize=(width / 100, height / 100), dpi=100, facecolor="white", layout="constrained")
    canvas = FigureCanvasAgg(plot)
    axes = plot.subplots(1, 3)
    plot.suptitle("Object angular velocity in world axes  |  measured time in milliseconds", fontsize=13)
    t = np.arange(len(states["Measured"])) * TIME_MS
    shades = ("#101820", "#1676a1", "#a34700", "#0b795e")
    lines = ("-", "--", "-.", ":")
    for component, ax in enumerate(axes):
        for (label, values), color, style in zip(states.items(), shades, lines, strict=True):
            ax.plot(t, values[:, 131 + component], label=label, color=color, linestyle=style,
                    linewidth=1.4, marker="o" if label == "Measured" else None, markersize=2.2)
        ax.axvline(event * TIME_MS, color="#795e9b", linestyle=":", linewidth=1.1, label="Event control")
        ax.axvline(tick * TIME_MS, color="#94a3b8", linewidth=1.3, label="Shown state")
        ax.set(xlabel="Time (ms)", ylabel=f"{('X', 'Y', 'Z')[component]} (rad/s)", xlim=(0, t[-1]))
        ax.tick_params(labelsize=8)
        ax.grid(color="#e2e8f0", linewidth=.5)
    axes[-1].legend(fontsize=7, frameon=False)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[:, :, :3]


def _row_manifest(tape, name, row, tick, n, states):
    details = dict(event=name, source_row=row, event_control=tick, event_ms=TIME_MS * tick, trace_controls=n,
                   run_id=int(tape["run_id"][row]), episode=int(tape["episode_id"][row, 0]),
                   reference_cursor=int(tape["cursor"][row, 0]),
                   source_contact_mode=MODE[int(tape["current_contact_mode"][row, 0])],
                   measured_contact_mode=[MODE[int(m)] for m in tape["end_contact_mode"][row, :n]])
    endpoints = {}
    for label, forecast in list(states.items())[1:]:
        error = _errors(states["Measured"][H:H+1], forecast[H:H+1])
        endpoints[label] = {channel: float(value[0]) if np.isfinite(value[0]) else None for channel, value in error.items()}
    details["h4_errors"] = endpoints
    return details


def render_comparison(directory, winner, output, tape_name):
    from ...assets import load_object_asset
    from ...ppo_render import HEIGHT, WIDTH, MovieRenderer, ffmpeg_path

    report_path, tape_path = directory / "qualification.json", directory / "physical_tapes.pt"
    report = read_json(report_path)
    if report["split"] != "qualification" or any(report.get(name, 0) for name in ("policy_updates", "actor_updates", "critic_updates")):
        raise ValueError("Render requires a frozen independent physics comparison")
    winner = winner or report["primary"]
    if winner not in {"e4a", "e4b", "e4c", "e4d", "locked"}:
        raise ValueError("Choose one locked E.4 candidate by qualification key")
    tape = _np_dict(_read(tape_path)[tape_name])
    forecasts = {}
    predictions = {}
    for key in ("d0_14k", "d0_40k", winner):
        if report["models"].get(key, {}).get("status") != "COMPARED":
            raise ValueError(f"Required model has no exact tape comparison: {key}")
        path = directory / "predictions" / f"{key}.pt"
        predictions[key] = dict(prediction_sha256=digest(path), checkpoint_sha256=report["models"][key].get("checkpoint_sha256"))
        forecasts[key] = _read(path)[tape_name].numpy()
        if forecasts[key].shape != tape["measured"].shape:
            raise ValueError(f"Prediction and measured tape shape mismatch for {key}")
    diverged = np.logical_or.reduce([~np.isfinite(value[:, :H]).all((1, 2)) for value in forecasts.values()])
    cases, counts = select_cases(tape, forecasts[winner], diverged)
    if not cases:
        raise ValueError("No eligible real independent motion cases for rendering")
    output.mkdir(parents=True, exist_ok=False)
    movie = output / "actual_vs_predicted.mp4"
    chart_height = 300
    encoder = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{2 * WIDTH}x{2 * HEIGHT + chart_height}", "-framerate", str(PLAYBACK_FPS), "-i", "-",
               "-an", "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(movie)]
    entries, packed, frames = [], {}, 0
    native_model = load_object_asset("cube1").load_model()
    with subprocess.Popen(encoder, stdin=subprocess.PIPE) as stream:
        try:
            for name, row, event in cases:
                total = min(int(tape["mask"][row].sum()), MAX_CONTROLS)
                source = tape["initial"][row:row+1]
                states = {label: np.concatenate((source, value[row, :total]), axis=0)
                          for label, value in chain((("Measured", tape["measured"]),),
                                                    ((DISPLAY[key], value) for key, value in forecasts.items()))}
                geometries = {label: _qposes(value) for label, value in states.items()}
                if not geometries["Measured"]["valid_geometry"].all():
                    raise ValueError("Registered measured endpoint contains invalid geometry")
                entries.append(_row_manifest(tape, name, row, event, total, states))
                packed.update({f"{name}/{label}/state": value for label, value in states.items()})
                packed.update({f"{name}/time_ms": np.arange(total + 1) * TIME_MS,
                               f"{name}/issued": tape["issued"][row, :total],
                               f"{name}/measured_contact_mode": tape["end_contact_mode"][row, :total],
                               f"{name}/measured_contact_known": tape["contact_label_valid"][row, :total]})
                errors = {label: _errors(states["Measured"], value) for label, value in list(states.items())[1:]}
                renderer = MovieRenderer(native_model, source[0, 116:119])
                try:
                    for tick in range(total + 1):
                        panels = []
                        frame_data = entries[-1]
                        for i, (label, geometry) in enumerate(geometries.items()):
                            valid = geometry["valid_geometry"][tick]
                            picture = renderer.draw(geometry, tick) if valid else np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
                            if i == 0:
                                known = bool(tape["contact_label_valid"][row, tick - 1]) if tick else bool(tape["current_contact_known"][row, 0])
                                mode = frame_data["measured_contact_mode"][tick - 1] if tick else frame_data["source_contact_mode"]
                                info = f"Endpoint load mode: {mode if known else 'unknown'} | episode {frame_data['episode']}"
                            elif valid:
                                error = errors[label]
                                info = f"Pose error: {error['object_position_mm'][tick]:.2f} mm | {error['object_rotation_deg'][tick]:.2f} deg"
                            else:
                                info = "Prediction diverged"
                            context = f"{tick * TIME_MS} ms (H{tick}) | event at {event * TIME_MS} ms | slow playback"
                            caption = name.replace("_", " ").capitalize() if i == 0 else "Recursive model on the same issued controls"
                            panels.append(_label(picture, f"{label} | {caption}", [context, info],
                                                 color=("#82e1df", "#efbe8c", "#fcce8e", "#b9e6ad")[i]))
                        plot = _omega_panel(states, tick, event, 2 * WIDTH, chart_height)
                        frame = np.ascontiguousarray(np.concatenate((np.concatenate(panels[:2], axis=1),
                                                                    np.concatenate(panels[2:], axis=1), plot), axis=0))
                        repeat = 6 if tick in (0, total) else 3 if tick == event else 1
                        stream.stdin.write(frame.tobytes() * repeat)
                        frames += repeat
                finally:
                    renderer.close()
        finally:
            stream.stdin.close()
        if stream.wait():
            raise RuntimeError("FFmpeg did not encode the actual/predicted comparison")
    trace = output / "actual_vs_predicted_trace.npz"
    np.savez_compressed(trace, **packed)
    manifest = dict(measured_source=tape_name, sample_seconds=.02, slow_playback_fps=PLAYBACK_FPS,
                    encoded_frames=frames, role="independent qualification", winner=winner,
                    report_sha256=digest(report_path), exact_physical_tape_sha256=digest(tape_path), predictions=predictions,
                    controls=MAX_CONTROLS, distinct_eligible_starts=counts, missing_events=[key for key, count in counts.items() if not count],
                    selection=dict(ordinary="Median H4 winner pose error among eligible successful cases when available",
                                   failure="Contact switch plus either model divergence or winner H4 error over 5 mm / 5 deg; worst winner first",
                                   right_push="Right-only throughout H4, measured object speed >= 0.02 m/s during H4",
                                   bilateral_rotation="Bilateral measured contact and object angular speed >= 0.5 rad/s at the same endpoint",
                                   transfer="Endpoint load-mode switch between opposite unilateral hands within H4"),
                    clips=entries, files={artifact.name: digest(artifact) for artifact in (trace, movie)})
    (output / "video_manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
