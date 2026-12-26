"""Build a reset bank of student-reached states from the teleop-sim student traces (chris's F1 lab,
~/dexgym/tools/s0_gt12_d435_1218/lab/*/trace.npz): reference frame, finger angles and rates, wrist and cube poses
and twists (finite differences, world frame), for DEXGYM_RESET_BANK. The five F1 test prefixes are left out."""
import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

HELD_OUT = {"f1_normal_1201", "f1_busy_1201", "f1_busy_1202", "f1_busy_1203", "f1_load_1203", "gt12_teacher_0"}
DT = .02


def twist(pose):  # (n, ..., 7) XYZW -> (n-1, ..., 6) linear, angular (world)
    lin = (pose[1:, ..., :3] - pose[:-1, ..., :3]) / DT
    q1, q0 = R.from_quat(pose[1:, ..., 3:].reshape(-1, 4)), R.from_quat(pose[:-1, ..., 3:].reshape(-1, 4))
    ang = (q1 * q0.inv()).as_rotvec().reshape(lin.shape) / DT
    return np.concatenate((lin, ang), -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lab", type=Path, default=Path.home() / "dexgym/tools/s0_gt12_d435_1218/lab")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--max-rotation-deg", type=float, default=60.)
    ap.add_argument("--max-position-mm", type=float, default=40.)
    args = ap.parse_args()
    keep = {k: [] for k in ("frame", "q", "qd", "wrist", "wrist_twist", "obj", "obj_twist", "rotation_deg", "source")}
    for trace in sorted(args.lab.glob("*/trace.npz")):
        name = trace.parent.name
        if name in HELD_OUT:
            continue
        z = np.load(trace)
        frame, q, wrist, obj = z["frame"], z["finger_q"], z["wrist"], z["obj"]
        if len(frame) < 3:
            continue
        qd, wt, ot = (q[1:] - q[:-1]) / DT, twist(wrist), twist(obj)
        rot, pos = z["object_rotation_deg"], z["object_position_mm"]
        ok = (rot[1:] <= args.max_rotation_deg) & (pos[1:] <= args.max_position_mm) & (np.diff(frame) == 1)
        index = np.flatnonzero(ok) + 1
        for k, v in (("frame", frame[index]), ("q", q[index]), ("qd", qd[index - 1]), ("wrist", wrist[index]),
                     ("wrist_twist", wt[index - 1]), ("obj", obj[index]), ("obj_twist", ot[index - 1]),
                     ("rotation_deg", rot[index]), ("source", np.full(len(index), name))):
            keep[k].append(v)
    bank = {k: np.concatenate(v) for k, v in keep.items()}
    bank = {k: (v.astype(np.float32) if v.dtype.kind == "f" else v) for k, v in bank.items()}
    np.savez_compressed(args.output, **bank)
    r = bank["rotation_deg"]
    print(len(r), "states from", len(set(bank["source"])), "traces; rotation >10deg", int((r > 10).sum()),
          ">20deg", int((r > 20).sum()), "frames", int(bank["frame"].min()), int(bank["frame"].max()))


if __name__ == "__main__":
    main()
