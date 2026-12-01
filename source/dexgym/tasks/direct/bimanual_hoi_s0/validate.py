"""Run the V1-A physical acceptance suite on native MuJoCo and MuJoCo Warp."""

import argparse
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform

import numpy as np

from .assets import load_model, validate_assets
from .physics import NativePhysics
from .validation import criteria
from .validation.backend_checks import backend_parity, reset_and_smoke
from .validation.contact_checks import run_contact_suite, run_floor_fixture
from .validation.runtime_checks import fall, joint_control, static_wrists, wrist_motion


FILES = {
    "asset_validation.json": ("A01", "A02", "A03", "A04"),
    "joint_control_validation.json": ("A05",),
    "wrist_motion_validation.json": ("A06", "A07"),
    "contact_validation.json": ("A08", "A09", "A10"),
    "backend_parity.json": ("A11",),
    "vectorized_smoke.json": ("A12",),
}


def blocked(reason):
    return dict(status="BLOCKED", reason=str(reason))


def failure(error):
    import traceback

    return dict(status="FAIL", reason=str(error), traceback=traceback.format_exc())


def checked(call):
    try:
        return call()
    except Exception as error:
        return failure(error)


def version_or_missing(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def encode(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value)!r}")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=encode) + "\n", encoding="utf-8")


def suite(name, count, render_output, device):
    shared_assets = checked(validate_assets)
    tests = {key: shared_assets.get(key, blocked("Asset validator did not return this test"))
             for key in ("A01", "A02", "A04")}
    bundle = dict(tests=tests)
    if shared_assets.get("status") == "FAIL":
        tests.update({key: shared_assets for key in ("A01", "A02", "A04")})
    model = load_model()
    if name == "warp":
        try:
            from .physics import WarpPhysics

            def factory(n, scene=model):
                return WarpPhysics(scene, num_envs=n, device=device)

            physics = factory(1)
        except (ImportError, RuntimeError) as error:
            return dict(tests={f"A{i:02}": blocked(error) for i in range(1, 13) if i != 11}, unavailable=str(error))
        from .validation import gpu_assets

        tests["A01"] = checked(lambda: gpu_assets.geometry(physics, tests["A01"]))
        tests["A02"] = checked(lambda: gpu_assets.mass_properties(physics))
        tests["A04"] = checked(lambda: gpu_assets.hands_and_solver(physics, tests["A04"]))
    else:
        def factory(n, scene=model):
            return NativePhysics(scene, num_envs=n)

        physics = factory(1)
    bundle["initial_tips"] = physics.read_state().fingertip_position
    bundle["joint_manifest"] = physics.layout.manifest()
    tested_fall = checked(lambda: fall(physics))
    if isinstance(tested_fall, tuple):
        tests["A03"], bundle["fall_trace"] = tested_fall
    else:
        tests["A03"] = tested_fall
    tested_joints = checked(lambda: joint_control(factory(41)))
    if isinstance(tested_joints, tuple):
        tests["A05"], bundle["joints"] = tested_joints
    else:
        tests["A05"] = tested_joints
    tests["A06"] = checked(lambda: static_wrists(physics))
    renderer = None
    if render_output is not None:
        try:
            from .validation.render import PhysicalRenderer

            renderer = PhysicalRenderer(model, render_output)
        except Exception as error:
            bundle["render"] = blocked(error)
    try:
        tests["A07"] = checked(lambda: wrist_motion(physics, renderer))
        tested_contacts = checked(lambda: run_contact_suite(physics, renderer))
    finally:
        if renderer is not None:
            renderer.close()
            expected = {"wrist_left_translate", "wrist_right_rotate", "wrist_combined_stop_reverse",
                        "free_fall", "left_palm", "right_palm", "bilateral_release"}
            missing = sorted(expected - renderer.counts.keys())
            bundle["render"] = {"status": "FAIL" if missing else "PASS", "frames": renderer.manifest,
                                "missing_scenarios": missing}
    if isinstance(tested_contacts, tuple):
        (tests["A08"], tests["A09"], tests["A10"]), bundle["contacts"] = tested_contacts
        floor = checked(lambda: run_floor_fixture(factory(1, load_model(ground=True))))
        if isinstance(floor, tuple):
            floor, bundle["contacts"]["optional_floor"] = floor
        tests["A08"]["optional_floor"] = floor
        tests["A08"]["checks"]["optional_floor"] = floor["status"] == "PASS"
        if floor["status"] != "PASS":
            tests["A08"]["status"] = "FAIL"
    else:
        for key in ("A08", "A09", "A10"):
            tests[key] = tested_contacts
    smokes = []
    sizes = {1, 8, count}
    if count >= 64:
        sizes.add(64)
    for n in sorted(sizes):
        cycles = criteria.LIMITS["A12"]["smoke_cycles"] if name == "warp" and n == 64 else 3
        print(f"{name} vectorized smoke: {n} worlds, {cycles} cycles", flush=True)
        smokes.append(checked(lambda: reset_and_smoke(factory(n), cycles=cycles, warp=name == "warp")))
    tests["A12"] = dict(status="PASS" if all(row["status"] == "PASS" for row in smokes) and count >= 64
                        else "FAIL" if any(row["status"] == "FAIL" for row in smokes) else "BLOCKED", worlds=smokes)
    return bundle


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("cpu", "warp", "both"), default="both")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--render", action="store_true", help="Save actual native simulation frames")
    args = parser.parse_args(argv)
    if args.num_envs < 1:
        parser.error("positive number of environments required")
    args.output.mkdir(parents=True, exist_ok=True)
    names = ("cpu", "warp") if args.backend == "both" else (args.backend,)
    runs = {}
    for name in names:
        print(f"V1-A {name} physical validation", flush=True)
        render_dir = args.output / "frames" if args.render and name == "cpu" else None
        runs[name] = suite(name, args.num_envs, render_dir, args.device)
        print(name, {key: value["status"] for key, value in runs[name]["tests"].items()}, flush=True)

    matrices = {name: run["tests"] for name, run in runs.items()}
    if all(name in runs and all(key in runs[name] for key in ("fall_trace", "joints", "contacts"))
           for name in ("cpu", "warp")):
        parity = checked(lambda: backend_parity(runs["cpu"], runs["warp"]))
    else:
        parity = blocked("Requires actual native and Warp traces from the same fixture run")
    negatives = blocked("Negative controls require a native fixture run")
    if "cpu" in runs:
        from .validation.negative_controls import negative_controls
        negatives = checked(negative_controls)
    write_json(args.output / "negative_controls.json", negatives)
    for filename, keys in FILES.items():
        payload = {"backend_parity": parity} if keys == ("A11",) else {
            key: {name: matrix[key] for name, matrix in matrices.items()} for key in keys
        }
        if filename == "contact_validation.json":
            payload["substep_traces"] = {name: run.get("contacts") for name, run in runs.items()}
        if filename == "asset_validation.json":
            payload["joint_manifest"] = {name: run.get("joint_manifest") for name, run in runs.items()}
        write_json(args.output / filename, payload)
    rendering = runs.get("cpu", {}).get("render", blocked("Native rendering was not requested"))
    if args.render:
        write_json(args.output / "render_frames.json", rendering)

    all_status = {f"A{i:02}": {name: matrices.get(name, {}).get(f"A{i:02}", {"status": "BLOCKED"})["status"]
                             for name in ("cpu", "warp")}
                  for i in range(1, 13) if i != 11}
    all_status["A11"] = {"parity": parity["status"]}
    flat = [s for row in all_status.values() for s in row.values()]
    flat.append(negatives["status"])
    flat.append(rendering["status"])
    overall = "FAIL" if "FAIL" in flat else "BLOCKED" if "BLOCKED" in flat else "PASS"
    report = dict(
        status=overall, phase="SIMULATION_PHYSICS_VALIDATION",
        frozen_threshold_sha256=sha256(Path(criteria.__file__).read_bytes()).hexdigest(),
        thresholds=criteria.LIMITS, deterministic_fixture_seed=criteria.SEED,
        backends=all_status, negative_controls=negatives["status"], rendering=rendering["status"],
        python=platform.python_version(), packages={name: version_or_missing(name)
                 for name in ("mujoco", "mujoco-warp", "warp-lang", "newton", "isaaclab")},
        requested_device=args.device, files=[*FILES, "negative_controls.json", "acceptance_report.json"],
    )
    write_json(args.output / "acceptance_report.json", report)
    print(json.dumps(dict(output=str(args.output), status=overall, tests=all_status), indent=2), flush=True)
    requested = [case["status"] for matrix in matrices.values() for case in matrix.values()]
    if args.backend == "both":
        requested.append(parity["status"])
    if "cpu" in runs:
        requested.append(negatives["status"])
    if args.render:
        requested.append(rendering["status"])
    return 0 if all(status == "PASS" for status in requested) else 1


if __name__ == "__main__":
    raise SystemExit(main())
