"""Run D2 reference checks, physical RSI qualification and zero-residual replay."""

import argparse
import json
import platform
import sys
from pathlib import Path

import mujoco
import numpy as np
import scipy

from .loader import OBJECT_ASSET_ID, REFERENCE_PATH, REFERENCE_SHA256, Reference
from .replay import zero_residual_replay
from .rsi import HORIZONS, geometry_candidates, layout_joint_names, qualify_rsi


def _json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _backend(name, asset, device):
    if name == "native":
        from ..physics.native import NativePhysics

        return NativePhysics(asset.load_model())
    from ..physics.warp import WarpPhysics

    return WarpPhysics(asset.load_model(), device=device)


def _sample_starts(qualification, horizon, count):
    starts = qualification.eligible_starts(horizon)
    indices = np.linspace(0, len(starts) - 1, min(count, len(starts)), dtype=int)
    return starts[indices].tolist()


def _trace(path, result):
    np.savez_compressed(path, **result.trace)
    return dict(**result.report, trace_path=path.name)


def _evaluate_backend(name, physics, reference, qualification, output, video):
    result = {}
    if qualification.mask[0]:
        if video:
            from .video import ReplayVideo

            path = output / f"zero_residual_{name}_physical.mp4"
            with ReplayVideo(physics.model, reference, path, f"Zero-residual actual physics | {name}") as recorder:
                full = zero_residual_replay(physics, reference, on_frame=recorder.physical_frame)
            file = dict(path=path.name, frames=recorder.frame_count, playback_fps=reference.fps)
        else:
            full = zero_residual_replay(physics, reference)
            file = None
        path = output / ("zero_residual_trace.npz" if name == "native" else "zero_residual_trace_warp.npz")
        result["full"] = dict(**_trace(path, full), video=file)
    else:
        result["full"] = dict(status="BLOCKED", reason="Physical reset boundary rejected frame zero",
                              diagnostics=qualification.rows[0])
    for horizon, count in ((50, 3), (150, 2)):
        result[str(horizon)] = []
        for start in _sample_starts(qualification, horizon, count):
            replay = zero_residual_replay(physics, reference, start=start, horizon=horizon)
            path = output / f"zero_residual_{name}_{horizon}_{start:04d}.npz"
            result[str(horizon)].append(_trace(path, replay))
    return result


def run(args):
    from ..assets import load_object_asset
    from ..physics.contract import Layout

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    asset = load_object_asset(OBJECT_ASSET_ID)
    model = asset.load_model()
    layout = Layout(model)
    reference = Reference.load(args.reference, model_joint_names=layout_joint_names(layout))
    raw = geometry_candidates(reference, layout)
    reference_audit = dict(
        stage="D2", reference_sha256=reference.sha256, expected_sha256=REFERENCE_SHA256,
        source_path=str(args.reference), object_asset_id=reference.object_asset_id,
        compiled_object_collision_geoms=len(layout.object_geom_ids),
        state_count=reference.num_states, control_intervals=reference.control_intervals,
        duration_s=reference.duration_s, recorded_hz=reference.fps, joint_mapping_count=len(reference.joint_names),
        rotation_convention="world XYZ in meters, XYZW quaternion",
        velocity_convention="world linear m/s and world angular rad/s, one-sided endpoints, central interior",
        geometry_invalid_indices=np.flatnonzero(~raw.mask).tolist(),
        geometry_start_counts={str(h): len(raw.eligible_starts(h)) for h in HORIZONS},
        environment=dict(platform=platform.platform(), python=platform.python_version(), numpy=np.__version__,
                         scipy=scipy.__version__, mujoco=mujoco.__version__), command=sys.argv,
    )
    _json(output / "reference_audit.json", reference_audit)
    _json(output / "reference_statistics.json", reference.statistics())

    if args.video:
        from .video import ReplayVideo

        path = output / "kinematic_reference.mp4"
        with ReplayVideo(model, reference, path, "Kinematic reference | prescribed poses") as recorder:
            recorder.kinematic(layout)
        reference_audit["kinematic_video"] = dict(path=path.name, frames=recorder.frame_count,
                                                  playback_fps=reference.fps)
        _json(output / "reference_audit.json", reference_audit)

    rsi, replay = {}, {}
    names = ("native", "warp") if args.backend == "both" else (args.backend,)
    for name in names:
        try:
            physics = _backend(name, asset, args.device)
        except (RuntimeError, ImportError, ValueError) as error:
            unavailable = dict(status="BLOCKED", reason=f"{type(error).__name__}: {error}")
            rsi[name] = replay[name] = unavailable
            print(f"D2 {name} blocked: {error}", flush=True)
            continue
        qualification = qualify_rsi(reference, physics)
        rsi[name] = qualification.report(reference)
        _json(output / "rsi_qualification.json", rsi)
        print(f"D2 {name}: {int(qualification.mask.sum())}/{reference.num_states} physical starts", flush=True)
        replay[name] = _evaluate_backend(name, physics, reference, qualification, output, args.video)
        _json(output / "zero_residual_report.json", replay)
        print(f"D2 {name}: full zero-residual run {replay[name]['full']['status']}", flush=True)
    _json(output / "rsi_qualification.json", rsi)
    _json(output / "zero_residual_report.json", replay)
    return 0 if all(replay[name].get("full", {}).get("status") == "EXECUTED" for name in names) else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=REFERENCE_PATH)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("native", "warp", "both"), default="both")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--video", action="store_true")
    return run(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
