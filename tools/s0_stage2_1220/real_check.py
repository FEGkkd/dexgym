"""Offline D435 frame-0 geometry check. CPU MuJoCo rays only, no GL, ROS or control.

The mask labels are *simulation projections*, never observations for the policy.
Measured RGB-D covers a different finger pose. Do not interpret a silhouette or
finger mismatch as an extrinsic error. No ICP, distance-based pruning or refit.
"""
from pathlib import Path
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_k] = "1"
import argparse
import json
import numpy as np
from scipy.spatial import cKDTree
import mujoco as mj

TOOLS = Path(__file__).resolve().parent.parent
HOME = Path.home()
HISTORICAL_PROFILE = "20261218T125937.613946Z-02b2dd47"
HISTORICAL_FRAME = HOME/"teleop_ws/artifacts/d435_handeye_20261218_185510/goto.npz"


def read(p):
    return json.loads(p.read_text())


def transform(T, points):
    return points @ T[:3, :3].T + T[:3, 3]


def calibrate(z, cfg, profile, stride):
    """Native depth -> RGB optics -> ray correction -> world/W. SI throughout."""
    kd, kc = z["Kd"], z["Kc"]
    R = z["R_depth_to_color"].reshape(3, 3).T  # ROS extrinsics are column major
    t = z["t_depth_to_color"].reshape(3)
    T = np.asarray(profile["T_simworld_camera"])
    W = np.asarray(cfg["world_from_reference"])
    p = cfg["placement"]
    errors = {
        "Rdc": np.max(np.abs(R - cfg["ext"]["R"])),
        "tdc_m": np.max(np.abs(t - cfg["ext"]["t"])),
        "Kd_px": np.max(np.abs(kd - np.reshape(cfg["depth"]["k"], (3, 3)))),
        "Kc_px": np.max(np.abs(kc - np.reshape(cfg["color"]["k"], (3, 3)))),
        "depth_world_R": np.max(np.abs(T[:3, :3] @ R - p["R"])),
        "depth_world_p_m": np.max(np.abs(transform(T, t) - p["pos"])),
        "world_from_reference": np.max(np.abs(W - profile["T_simworld_reference"])),
        "reference_from_color": np.max(np.abs(np.linalg.solve(W, T) - profile["T_reference_camera"])),
    }
    checks = {k: float(v) for k, v in errors.items()}
    if any(x > (1.e-3 if k.endswith("_px") else 1.e-5) for k, x in checks.items()):
        raise ValueError(f"Frame/calibration mismatch: {checks}")

    vs, us = np.nonzero(z["depth"][::stride, ::stride])
    v, u = vs * stride, us * stride
    dep = z["depth"][v, u].astype(float) * .001
    rays = np.stack(((u - kd[0, 2])/kd[0, 0], (v - kd[1, 2])/kd[1, 1], np.ones_like(dep)), 1)
    color = (dep[:, None] * rays) @ R.T + t
    a, b, c = profile["depth_correction"]["a_b_c"]
    factor = a + (b * color[:, 0] + c * color[:, 1]) / color[:, 2]
    corrected = color / factor[:, None]
    uv = np.rint((corrected @ kc.T)[:, :2] / corrected[:, 2:3])
    lo, hi = cfg["z_limits_m"]
    inside = (corrected[:, 2] > lo) & (corrected[:, 2] < hi)
    inside &= ((uv >= 0) & (uv < np.array(z["color"].shape[1::-1]))).all(1)
    pts = transform(T, corrected[inside])
    raw = transform(T, color[inside])
    ref = (pts - W[:3, 3]) @ W[:3, :3]
    return pts, raw, (np.abs(ref) < cfg["roi_ref_m"]).all(1), transform(T, t), checks


def classify(model):
    labels = np.full(model.ngeom + 1, "other", dtype="<U24")  # -1 = missed ray
    for i, bid in enumerate(model.geom_bodyid):
        name = model.body(int(bid)).name
        for side in ("L", "R"):
            prefix = side.lower() + "_"
            if name in (f"Link7_{side}", f"TCP_Link_{side}", prefix + "mount"):
                labels[i] = side + "_flange"
            elif name.startswith(("Link", "Base_")) and name.endswith("_" + side):
                labels[i] = side + "_arm"
            elif name == prefix + "wrist":
                labels[i] = side + "_wrist"
            elif name.startswith(prefix):
                labels[i] = side + "_fingers"
    return labels


def simulate(lab, q, origin, points):
    model = mj.MjModel.from_xml_path(str(lab))
    data = mj.MjData(model)
    with np.load(lab.with_name("saved_qpos.npz")) as saved:
        initial = saved["initial_qpos"].reshape(-1)
    data.qpos[:len(initial)] = initial
    arm_order = [f"Joint{i}_{s}" for s in ("L", "R") for i in range(1, 8)]
    for name, angle in zip(arm_order, q.reshape(14)):
        data.qpos[int(model.joint(name).qposadr[0])] = angle
    mj.mj_forward(model, data)
    # Intersect each corrected measurement direction with visible lab surfaces.
    # A ray hits only the closest geometry, so the table can occlude a robot link.
    rays = points - origin
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    ids = np.full(len(points), -1, dtype=np.int32)
    dist = np.full(len(points), -1., dtype=np.float64)
    groups = np.array([1, 1, 0, 0, 1, 1], dtype=np.uint8)
    for i in range(0, len(points), 8192):
        sl = slice(i, i + 8192)
        args = (model, data, np.ascontiguousarray(origin), np.ascontiguousarray(rays[sl]).ravel(),
                groups, 1, -1, ids[sl], dist[sl])
        n = len(ids[sl])
        try:
            mj.mj_multiRay(*args, n, 2.0)
        except TypeError:  # MuJoCo versions with an explicit optional normal buffer
            mj.mj_multiRay(*args, None, n, 2.0)
    labels = classify(model)[np.where(dist > 0, ids, -1)]
    return labels, origin + rays * dist[:, None]


def stats(real, raw, sim, idx):
    n = int(idx.sum())
    if not n:
        return {"n": 0}
    # Distance to sampled visible points is an upper bound on distance to mesh.
    tree = cKDTree(sim[idx])
    nn = tree.query(real[idx])[0] * 1000
    before = tree.query(raw[idx])[0] * 1000
    ray = np.linalg.norm(sim[idx] - real[idx], axis=1) * 1000
    return dict(n=n, raw_p50_mm=float(np.median(before)), p50_mm=float(np.median(nn)),
                p90_mm=float(np.percentile(nn, 90)), ray_p50_mm=float(np.median(ray)),
                within_5mm=float(np.mean(nn <= 5.)))


def run(args):
    cfg = read(args.camera)
    pid = read(args.calib / "active.json")["profile_id"]
    profile = read(args.calib / "profiles" / pid / "calibration.json")
    if profile["profile_id"] != pid:
        raise ValueError("Active hand-eye ID does not match its calibration")
    if args.diagnose_active and (pid != HISTORICAL_PROFILE or
                                 args.calib.resolve() != (HOME/"hoi_ws/calibrations/d435_robot").resolve() or
                                 args.frame.resolve() != HISTORICAL_FRAME.resolve()):
        raise ValueError("Diagnostic mode is restricted to the existing active profile and archived frame")
    if not profile["accepted"] and not args.diagnose_active:
        raise ValueError("Unaccepted active hand-eye profile. Historical inspection only: --diagnose-active")
    lr_mm = float(profile["quality"]["base_left_to_right_vs_model"]["mm"])
    if args.diagnose_active and not (profile["accepted"] is False and abs(lr_mm - 14.6) < .01):
        raise ValueError("Active diagnostic profile status changed; review before rerunning")
    with np.load(args.frame, allow_pickle=False) as z:
        pts, raw, roi, origin, errors = calibrate(z, cfg, profile, args.stride)
        q = z["q"].reshape(14)
        lag = (int(z["depth_stamp_ns"]) - int(z["color_stamp_ns"])) / 1.e6
    label, sim = simulate(args.lab, q, origin, pts)
    rigid = np.isin(label, ["L_arm", "R_arm", "L_flange", "R_flange"])
    masks = {"arm_and_flange": rigid}
    for side in ("L", "R"):
        masks[side + "_rigid"] = rigid & np.char.startswith(label, side)
        for group in ("arm", "flange", "wrist", "fingers"):
            key = side + "_" + group
            masks[key] = label == key
    metrics = {
        name: {k: stats(pts, raw, sim, v & keep) for k, v in masks.items()}
        for name, keep in (("full_fov", np.ones(len(pts), bool)), ("roi", roi))
    }
    base = metrics["full_fov"]["arm_and_flange"]
    return dict(
        profile=pid, placement_source=cfg["placement"].get("source", {}).get("calibration_profile"),
        diagnostic_only=bool(args.diagnose_active), calibration_accepted=profile["accepted"],
        calibration_status=("Manually active, acceptance failed. Geometry diagnostics only; "
                            "not an acceptance decision or authorization for motion."
                            if args.diagnose_active else "Accepted calibration, offline inspection only."),
        left_right_mm=lr_mm, left_right_limit_mm=(10.0 if args.diagnose_active else None),
        gate_limits=profile.get("gate_limits"), calibration_gates=profile.get("gates"),
        calibration_max_abs=errors, depth_correction=profile["depth_correction"]["a_b_c"],
        frame=str(args.frame), lab=str(args.lab), rgb_older_ms=lag,
        sample="Valid native depth pixels on stride grid, corrected in RGB frame, "
               "RGB bounds & z limits, no distance clipping. ROI is a separate diagnostic.",
        stride=args.stride, z_limits_m=cfg["z_limits_m"], roi_ref_m=cfg["roi_ref_m"],
        n_valid=len(pts), n_roi=int(roi.sum()),
        arm_pose="goto.q, left then right, Joint1..7, radians",
        hand_pose="saved_qpos.initial_qpos, unsynchronized with real fingers",
        metrics="Simulation first-hit labels (not measured segmentation), corrected point to nearest "
                "visible simulated point of same mask on same rays. ray_p50 uses same ray only. "
                "Distances upper-bound point-to-mesh; a single static view cannot validate motion.",
        groups=metrics, gate="full_fov arm_and_flange p50_mm <= 5, both arms represented",
        pass_arm_5mm=bool(base.get("p50_mm", np.inf) <= 5 and all(
            metrics["full_fov"][s+"_rigid"]["n"] for s in ("L", "R"))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--frame", type=Path, default=HISTORICAL_FRAME)
    ap.add_argument("--diagnose-active", action="store_true",
                    help="Inspect only the manually active, unaccepted 20261218 archive. No live inputs.")
    ap.add_argument("--calib", type=Path, default=HOME/"hoi_ws/calibrations/d435_robot")
    ap.add_argument("--camera", type=Path, default=TOOLS/"s0_d435_1218/d435.json")
    ap.add_argument("--lab", type=Path, default=TOOLS/"s0_sim2sim_lab_20261218/lab.xml")
    ap.add_argument("--stride", type=int, default=2)
    args = ap.parse_args()
    if args.stride < 1:
        ap.error("stride must be positive")
    result = run(args)
    report = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(report)
    print(report, end="")
