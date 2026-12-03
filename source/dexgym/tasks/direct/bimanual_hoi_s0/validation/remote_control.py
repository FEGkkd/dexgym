"""D1 asset, free-body, contact, and Native/Warp parity validation."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

import mujoco
import numpy as np

from ..assets import REMOTE_CONTROL_ASSET_ID, load_object_asset
from ..physics import CONTROL_DT, PHYSICS_DT, SUBSTEPS, InitialState, Layout, NativePhysics, object_contact_regions


REFERENCE_SHA256 = "703f43756d434611830e93815ea4b015bf48adb7e6e7dacf8ce55d3a4c5fdf33"
BASE_COMMIT = "2d5fc73286242c149c528bff81ad2de076211039"
REFERENCE = Path("data/hoi/processed/remote_control_0820_take01/reference.npz")
# Independent short fixture limits in SI units. The mesh AABB tolerance includes the declared
# native-to-STL error. Contact parity is measured over one solve cycle with a hard object.
LIMITS = {
    "aabb_error_m": 5e-7,
    "mass_error_kg": 1e-10,
    "com_error_m": 1e-10,
    "inertia_error_kg_m2": 1e-10,
    "freefall_position_error_m": 2e-5,
    "freefall_speed_error_m_s": 5e-4,
    "force_speed_error_m_s": 5e-4,
    "parity_contact_position_error_m": 2e-3,
    "parity_contact_angle_error_rad": .15,
}


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _asset_metrics(model, asset):
    layout = Layout(model, object_asset=asset)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    body, visual = layout.object_body_id, layout.object_visual_geom_id
    mesh = model.geom_dataid[visual]
    offset = model.mesh_vertadr[mesh]
    vertices = model.mesh_vert[offset:offset + model.mesh_vertnum[mesh]].astype(float)
    world_vertices = vertices @ data.geom_xmat[visual].reshape(3, 3).T + data.geom_xpos[visual]
    native_vertices = (world_vertices - data.xpos[body]) @ data.xmat[body].reshape(3, 3)
    aabb = np.stack((native_vertices.min(axis=0), native_vertices.max(axis=0)))
    basis = np.empty(9)
    mujoco.mju_quat2Mat(basis, model.body_iquat[body])
    basis = basis.reshape(3, 3)
    inertia = basis @ np.diag(model.body_inertia[body]) @ basis.T
    nominal = asset.metadata
    errors = {
        "aabb_error_m": float(np.max(np.abs(aabb - nominal["aabb_m"]))),
        "mass_error_kg": float(abs(model.body_mass[body] - nominal["mass_kg"])),
        "com_error_m": float(np.max(np.abs(model.body_ipos[body] - nominal["center_of_mass_m"]))),
        "inertia_error_kg_m2": float(np.max(np.abs(inertia - nominal["inertia_kg_m2_at_com_in_object_axes"]))),
    }
    body_contract = (model.neq == 0 and model.nmocap == 0 and model.body_parentid[body] == 0
                     and np.all(model.body_inertia[body] > 0) and model.body_mass[body] > 0)
    passed = body_contract and all(value <= LIMITS[key] for key, value in errors.items())
    return {
        "status": "PASS" if passed else "FAIL",
        "asset_id": asset.asset_id,
        "scene_sha256": _sha256(asset.scene_path),
        "geometry_manifest_sha256": _sha256(asset.manifest_path),
        "colliders": len(layout.object_geom_ids),
        "mass_kg": float(model.body_mass[body]),
        "mass_source": nominal["mass_properties_source"],
        "center_of_mass_m": model.body_ipos[body].tolist(),
        "inertia_at_com_in_object_axes_kg_m2": inertia.tolist(),
        "sliding_friction": float(model.geom_friction[layout.object_geom_id, 0]),
        "friction_source": nominal["friction_source"],
        "object_aabb_m": aabb.tolist(),
        "model_equality_constraints": int(model.neq),
        "model_mocap_bodies": int(model.nmocap),
        "errors": errors,
    }


def _external_force(physics, force):
    """Only the independent force-response fixture issues an object force."""
    body = physics.layout.object_body_id
    if isinstance(physics, NativePhysics):
        physics.data[0].xfrc_applied[body, :3] = force
    else:
        import torch
        import warp as wp

        with physics.simulation_stream():
            target = wp.to_torch(physics.data.xfrc_applied)
            target[0, body, :3] = torch.as_tensor(force, device=target.device, dtype=target.dtype)


def _free_dynamics(physics):
    pose = np.array([1.0, -0.2, 0.8, 0.0, 0.0, 0.0, 1.0])
    physics.reset(initial_state=InitialState(object_pose=pose))
    start = physics.read_state()
    steps = 5
    for _ in range(steps):
        end = physics.step_control()
    n = steps * SUBSTEPS
    predicted_fall = 9.81 * PHYSICS_DT**2 * n * (n + 1) / 2
    position_error = abs(float(start.object_pose[0, 2] - end.object_pose[0, 2]) - predicted_fall)
    speed_error = abs(float(end.object_twist[0, 2]) + 9.81 * n * PHYSICS_DT)
    fall_contact_count = len(physics.read_contacts().end[0])
    physics.reset(initial_state=InitialState(object_pose=pose))
    force_n = 0.02
    _external_force(physics, [force_n, 0.0, 0.0])
    for _ in range(steps):
        forced = physics.step_control()
    _external_force(physics, [0.0, 0.0, 0.0])
    mass = physics.model.body_mass[physics.layout.object_body_id]
    expected_speed = force_n * steps * CONTROL_DT / mass
    force_error = abs(float(forced.object_twist[0, 0]) - expected_speed)
    passed = (fall_contact_count == 0 and position_error <= LIMITS["freefall_position_error_m"]
              and speed_error <= LIMITS["freefall_speed_error_m_s"] and force_error <= LIMITS["force_speed_error_m_s"])
    return {
        "status": "PASS" if passed else "FAIL", "control_cycles_per_trial": steps, "physics_substeps_per_trial": n,
        "freefall_end_speed_m_s": float(end.object_twist[0, 2]), "freefall_contact_count": fall_contact_count,
        "freefall_position_error_m": position_error, "freefall_speed_error_m_s": speed_error,
        "fixture_force_n": force_n, "known_force_end_speed_m_s": float(forced.object_twist[0, 0]),
        "force_speed_error_m_s": force_error,
    }


def _hand_contact(physics, reference):
    frame = 25
    physics.reset(initial_state=InitialState(
        finger_q=reference["q_ref"][frame], finger_qd=reference["qd_ref"][frame],
        wrist_pose=reference["wrist_pose_ref"][frame], wrist_twist=reference["wrist_twist_ref"][frame],
        object_pose=reference["object_pose_ref"][frame], object_twist=reference["object_twist_ref"][frame],
    ))
    initial = physics.read_state()
    end = physics.step_control(capture_substeps=True)
    contacts = [contact for world in physics.read_contacts().substeps for contact in world[0]
                if contact.hand_side is not None]
    regions = object_contact_regions(contacts)
    unique_colliders = {hit.object_geom for hit in contacts}
    state_changes = len(physics.last_substeps) == SUBSTEPS and np.linalg.norm(end.object_pose - initial.object_pose) > 0
    passed = bool(state_changes and len(unique_colliders) > 1 and regions.any(axis=1).all()
                  and np.array_equal(regions, object_contact_regions(contacts * 2)))
    return {
        "status": "PASS" if passed else "FAIL", "reference_frame": frame, "solver_steps": len(physics.last_substeps),
        "contact_constraints_over_one_cycle": len(contacts), "distinct_object_colliders_touched": len(unique_colliders),
        "loaded_hand_regions": regions.tolist(), "initial_object_pose": initial.object_pose[0].tolist(),
        "end_object_pose": end.object_pose[0].tolist(),
    }


def _backend(model, asset, reference, backend, device):
    if backend == "native":
        physics = NativePhysics(model, object_asset=asset)
    else:
        try:
            import torch
            from ..physics import WarpPhysics
        except ImportError as error:
            return {"status": "BLOCKED", "reason": str(error)}
        if not torch.cuda.is_available():
            return {"status": "BLOCKED", "reason": "CUDA device is unavailable"}
        physics = WarpPhysics(model, object_asset=asset, device=device)
    free = _free_dynamics(physics)
    contact = _hand_contact(physics, reference)
    return {"status": "PASS" if free["status"] == contact["status"] == "PASS" else "FAIL",
            "free_body": free, "hand_object_contact": contact}


def _parity(runs):
    if set(runs) != {"native", "warp"} or any(run["status"] == "BLOCKED" for run in runs.values()):
        return {"status": "BLOCKED", "reason": "Native and CUDA Warp must both execute"}
    a, b = [np.asarray(runs[backend]["hand_object_contact"]["end_object_pose"]) for backend in ("native", "warp")]
    error_m = float(np.linalg.norm(a[:3] - b[:3]))
    unit_a, unit_b = (pose[3:] / np.linalg.norm(pose[3:]) for pose in (a, b))
    angle_rad = float(2 * np.arccos(np.clip(abs(np.dot(unit_a, unit_b)), 0.0, 1.0)))
    passed = error_m <= LIMITS["parity_contact_position_error_m"] and angle_rad <= LIMITS["parity_contact_angle_error_rad"]
    return {"status": "PASS" if passed else "FAIL", "position_error_m": error_m, "rotation_error_rad": angle_rad}


def _json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", default=REFERENCE, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--backend", choices=("native", "warp", "both"), default="both")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--input-commit", default=BASE_COMMIT)
    args = parser.parse_args()
    reference_sha = _sha256(args.reference)
    if reference_sha != REFERENCE_SHA256:
        raise ValueError("D1 contact fixture requires the frozen V1-D reference")
    asset = load_object_asset(REMOTE_CONTROL_ASSET_ID)
    model = asset.load_model()
    identity = _asset_metrics(model, asset)
    backends = ("native", "warp") if args.backend == "both" else (args.backend,)
    with np.load(args.reference, allow_pickle=False) as reference:
        runs = {name: _backend(model, asset, reference, name, args.device) for name in backends}
    parity = _parity(runs)
    versions = {"python": platform.python_version(), "mujoco": mujoco.__version__, "platform": platform.platform()}
    if "warp" in runs and runs["warp"]["status"] != "BLOCKED":
        import torch

        versions.update({name: importlib.metadata.version(name) for name in ("mujoco-warp", "warp-lang")})
        versions["gpu"] = torch.cuda.get_device_name(args.device)
    statuses = {identity["status"], parity["status"], *(run["status"] for run in runs.values())}
    status = "FAIL" if "FAIL" in statuses else "BLOCKED" if "BLOCKED" in statuses else "PASS"
    args.output.mkdir(parents=True, exist_ok=True)
    _json(args.output / "asset_manifest.json", json.loads(asset.manifest_path.read_text(encoding="utf-8")))
    _json(args.output / "asset_validation.json", identity)
    _json(args.output / "backend_parity.json", parity)
    _json(args.output / "d1_physics.json", {
        "stage": "D1", "status": status, "reason": parity.get("reason"),
        "input_commit": args.input_commit, "output_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "reference_sha256": reference_sha, "scene_sha256": identity["scene_sha256"],
        "command": [sys.executable, "-m", __spec__.name, *sys.argv[1:]], "seed": None, "versions": versions,
        "thresholds": LIMITS, "fixture_count_per_backend": 3, "backends": runs,
        "parity": parity, "artifact_directory": str(args.output.resolve()),
    })
    print(f"D1 {status}. Reports in {args.output}")
    if status == "FAIL":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
