"""Robot runs and simulated runs of the same policy on one clock.

Robot: ~/.local/state/dex-sim2real/pose_runs style folders (150 Hz-free: one row per control, poses.npy one row per picture).
Simulation: check_sim.py case folders (truth.npy, hands.npz).
Block error = pose of the block in the frame of the reference pose the policy is asked to be at NOW (goal clock), after the choice of the equal orientation.
The robot's block pose is interpolated to the moment a control ENDS, which is when the simulation stores its truth; until 2026-12-26 the next later picture was taken."""
import glob, json, os, sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[2]; DATA = Path(os.environ.get("SIM_ALIGN", REPO/"artifacts/sim_align"))
sys.path.insert(0, str(HERE.parent/"cube1_wristobs/deploy")); import pose_core as C
FINGERS = "Lth Lin Lmi Lri Lli Rth Rin Rmi Rri Rli".split(); START_HOLD = 10; N = 714
RUNS = dict(fc_46000="20261225T131022 20261225T131221 20261225T131343 20261225T131457 20261225T131628 20261225T131755",
            v_42000="20261224T201827 20261224T201943 20261224T202123 20261224T202256 20261224T202530 20261224T202755",
            k6_20000="20261225T183525 20261225T183756 20261225T183918",
            k8_22000="20261225T190130 20261225T190302 20261225T190409 20261225T191134 20261225T191257 20261225T191433 20261225T193152",
            k8_failed="20261225T192902 20261225T193029", k4_15000="20261225T142514 20261225T142924")
RUNS = {k: v.split() for k, v in RUNS.items()}
bundle = C.Bundle(DATA/"new1_v_42000_low.npz"); geometry = C.Geometry(bundle, json.loads((DATA/"runs/cal.json").read_text()))
ref = np.asarray(bundle.d["object_ref"]); IREF = np.linalg.inv(np.stack([C.mat(p) for p in ref])); WORLD = np.asarray(bundle.d["world_from_reference"])[:3, :3]
SYM = [np.block([[np.asarray(s)[:3, :3], np.zeros((3, 1))], [np.zeros((1, 3)), 1]]) for s in C.box_rotations()]
goal = lambda k: np.clip(np.asarray(k)+1-START_HOLD, 0, len(ref)-1)   # reference frame after control k


def equal(M0): return min(SYM, key=lambda s: C.angle((IREF[0]@M0@s)[:3, :3]))


def interpolate(T, X, t):
    """poses X (n, 4, 4) at times T -> at times t (outside: nearest)."""
    t = np.clip(t, T[0], T[-1]); q = Rot.from_matrix(X[:, :3, :3]); O = np.tile(np.eye(4), (len(t), 1, 1)); O[:, :3, :3] = Slerp(T, q)(t).as_matrix(); O[:, :3, 3] = np.stack([np.interp(t, T, X[:, i, 3]) for i in range(3)], 1); return O


def error(M, k=None):
    """(n, 6): position mm in the lab's axes, turn deg as a rotation vector in the block's axes."""
    k = np.arange(len(M)) if k is None else k; D = IREF[goal(k)]@M; return np.c_[(1000*(M[:, :3, 3]-ref[goal(k), :3]))@WORLD.T, Rot.from_matrix(D[:, :3, :3]).as_rotvec(degrees=True)]


def robot(run, poses=None, shift=0.):
    """poses: other block poses (time s after the first control, 4x4 in the camera frame) instead of the localizer's."""
    d = DATA/"runs"/run; d = d if (d/"meta.json").exists() else Path.home()/".local/state/dex-sim2real/pose_runs"/run; t0 = json.loads((d/"meta.json").read_text())["t0"]; P = np.load(d/"poses.npy"); P = P[P[:, 0] != 0]; s = np.load(d/"stamps.npy")[:N].astype(np.int64); n = int((s[:, 0] > 0).sum()); st = (s[:n, 0]-t0)/1e9
    T = P[:, 0]/1e9; X = np.stack([geometry.reference_camera@C.mat(p) for p in P[:, 2:]]); u, i = np.unique(T, return_index=True); T, X = u, X[i]; sy = equal(interpolate(T, X, st[8:9])[0])
    if poses is not None: T, X = poses[0]+st[0], np.stack([geometry.reference_camera@p for p in poses[1]])
    M = interpolate(T, X, st+.02+shift)@sy; j = np.load(d/"joints.npy")[:n]; c = np.load(d/"cmd.npy")[:n]
    return dict(M=M, e=error(M), q=j[:, 14:54], arm=j[:, :14], cmd=c[:, 14:54], wcmd=c[:, :14], wrist=np.load(d/"wrist.npy")[:n], t=st-st[0], T=T-st[0], X=X@sy, n=n)


def sims(policy, group="main"):
    out = []
    for f in sorted(glob.glob(str(DATA/f"exam/{policy}/{group}_{policy}__*/truth.npy")), key=lambda f: int(f.split("__")[1].split("/")[0])):
        T = np.load(f); H = np.load(Path(f).with_name("hands.npz"))["hands"]; M = np.tile(np.eye(4), (len(T), 1, 1)); M[:, :3, :3] = Rot.from_quat(T[:, 57:61]).as_matrix(); M[:, :3, 3] = T[:, 54:57]
        if len(T) < 15: continue
        M = M@equal(M[8]); out.append(dict(M=M, e=error(M), q=H[:, 40:80], cmd=H[:, :40], n=len(T), kept=len(T) >= N, id=int(f.split("__")[1].split("/")[0])))
    return out


def stack(rows, key, n=N):
    o = np.full((len(rows), n)+rows[0][key].shape[1:], np.nan); [o[i].__setitem__(slice(0, min(n, len(r[key]))), r[key][:n]) for i, r in enumerate(rows)]; return o
