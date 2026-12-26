"""New 1 with its fast parts slowed until no arm joint needs more than SHARE of its speed cap (2026-12-25).

Why: at 48.6 deg/s the real joints stay 4.7 deg behind the command and the controller stops at 5.0; the clip asks for up to
2.2 times that speed in a quarter of its frames.  Parts that are slow enough keep their timing; frame 0 and the start hold
do not change, so the start banks stay valid.  The wrist path is first smoothed as in the package that runs on the robot
(deploy/smooth_ref.py --wrist 3, 2026-12-23): the clip itself jumps up to 4 mm within one frame.  Writes the clip, its pins, the arm speed table and copies of the banks.
usage (remote.sh, from the repository root): PYTHONPATH=source python slow_clip.py [SHARE=0.9] [TAG=s NAME=slow]
Reads artifacts/cube_new1, writes artifacts/cube_new1TAG. SHARE 99 with TAG=m NAME=smooth: the original timing, only the wrist path
smoothed as on the robot (chris dropped the slowed motion on 2026-12-25 20:05).
"""
from hashlib import sha256
from pathlib import Path
import json, shutil, sys

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation as R, RotationSpline

SHARE = float(sys.argv[1]) if len(sys.argv) > 1 else .9
TAG, NAME = (sys.argv[2], sys.argv[3]) if len(sys.argv) > 3 else ("s", "slow")
OLD, NEW = "0fa188a9/000605_000995_easy", f"0fa188a9/000605_000995_{NAME}"
a, b = Path("artifacts/cube_new1"), Path(f"artifacts/cube_new1{TAG}")
table = np.load(a / "banks/arm_speed_new1_low.npz")
P, cap = table["speed_per_twist"], float(table["cap_rad_s"])
sys.path.insert(0, str(Path(__file__).parent / "deploy"))
from smooth_ref import smooth_pose
from dexgym.tasks.direct.bimanual_hoi_s0.reference.cube1 import MOUNT_TO_WRIST_M, MOUNT_TO_WRIST_WXYZ
src = a / "library/trajectories" / OLD
z = dict(np.load(src / "robot.npz")); h = dict(np.load(src / "human.npz"))


def wrist_of(mount):
    """The wrist path (scalar last) of the hand mounts (scalar first), as the loader makes it."""
    out = np.zeros_like(mount, float)
    for s in range(2):
        basis = R.from_quat(np.roll(mount[:, s, 3:], -1, -1))
        out[:, s, :3] = mount[:, s, :3] + basis.apply(MOUNT_TO_WRIST_M[s])
        out[:, s, 3:] = (basis * R.from_quat(np.roll(MOUNT_TO_WRIST_WXYZ[s], -1))).as_quat()
    return out


z["wrist_pose_ref"] = smooth_pose(z["wrist_pose_ref"].astype(float), 3.)
w = wrist_of(z["wrist_pose_ref"])
w[..., 3:] *= np.where((w[..., 3:] * table["wrist_ref"][..., 3:]).sum(-1, keepdims=True) < 0, -1., 1.)


def rate(w, P):
    """Arm joint speeds as a share of the cap, 14 per frame."""
    v = np.gradient(w[..., :3], .02, axis=0)
    r = [R.from_quat(w[:, s, 3:]) for s in range(2)]
    o = np.stack([(q[2:] * q[:-2].inv()).as_rotvec() / .04 for q in r], 1)
    o = np.concatenate((o[:1], o, o[-1:]))
    return np.abs(gaussian_filter1d(np.einsum("nsjk,nsk->nsj", P, np.concatenate((v, o), -1)).reshape(len(w), 14), 2, axis=0)) / cap


r = rate(w, P)
print("now: peak %.2f of the cap, over it %.0f %%" % (r.max(), 100 * (r.max(1) > 1).mean()))
n = len(w)
f = gaussian_filter1d(maximum_filter1d(np.maximum(1, r.max(1) / SHARE), 9), 4)
f[:30] = 1.
t = np.r_[0, np.cumsum(f[:-1])]
m = int(np.floor(t[-1] + 1e-6)) + 1
T = np.interp(np.arange(m), t, np.arange(n)); T[-1] = n - 1
old = np.arange(n)


def line(x):
    s = np.asarray(x, float).reshape(n, -1)
    return CubicSpline(old, s)(T).reshape(m, *x.shape[1:])


def turn(q, first):
    """Rotations at the new frames; first = the real part of the quaternion comes first. Signs follow the old frames."""
    x = np.roll(q, -1, -1) if first else q
    y = RotationSpline(old, R.from_quat(x))(T).as_quat()
    y = np.roll(y, 1, -1) if first else y
    return y * np.where((y * q[np.rint(T).astype(int)]).sum(-1, keepdims=True) < 0, -1., 1.)


def tips(z):
    """Fingertips from the hand model at the new frames: the loader accepts 0.02 mm, splines between frames are up to 1.5 mm off."""
    from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
    from dexgym.tasks.direct.bimanual_hoi_s0.physics.contract import Layout
    from dexgym.tasks.direct.bimanual_hoi_s0.reference import cube1
    from dexgym.tasks.direct.bimanual_hoi_s0.reference.rsi import layout_joint_names
    layout = Layout(load_object_asset("cube1").load_model())
    names = layout_joint_names(layout)
    q = np.zeros((m, 40)); q[:, [names.index(x) for x in z["robot_joint_names"].ravel().tolist()]] = z["q_ref"]
    points, depth = cube1._fk(layout, q, wrist_of(z["wrist_pose_ref"]), z["object_pose_ref"][:, [0, 1, 2, 4, 5, 6, 3]])
    print("overlap max %.2f mm, frames over 2 mm %d of %d" % (1e3 * depth.max(), (depth.reshape(m, -1).max(1) > .002).sum(), m))
    return points[:, :, 4::4]


near = np.rint(T).astype(int)
dst = b / "library/trajectories" / NEW; dst.mkdir(parents=True, exist_ok=True)
clock = int(z["timestamps_ns"][0]) + np.arange(m, dtype=np.int64) * 20_000_000
wrist = line(z["wrist_pose_ref"]); obj = line(z["object_pose_ref"])
for s in range(2): wrist[:, s, 3:] = turn(z["wrist_pose_ref"][:, s, 3:], True)
obj[:, 3:] = turn(z["object_pose_ref"][:, 3:], True)
lo, hi = z["q_ref"].min(0), z["q_ref"].max(0)
z.update(frame_ids=np.arange(m), timestamps_ns=clock, timestamps=np.arange(m) * .02, q_ref=np.clip(line(z["q_ref"]), lo, hi), wrist_pose_ref=wrist,
         object_pose_ref=obj, human_keypoints_w=line(z["human_keypoints_w"]), robot_tip_positions_w=line(z["robot_tip_positions_w"]),
         source_frame_ids=z["source_frame_ids"][near])
pose = np.tile(np.eye(4), (m, 1, 1)); pose[:, :3, 3] = line(h["object_pose"][:, :3, 3])
pose[:, :3, :3] = RotationSpline(old, R.from_matrix(h["object_pose"][:, :3, :3]))(T).as_matrix()
h.update(frame_ids=np.arange(m), timestamps=clock, nearest_source_frame_id=h["nearest_source_frame_id"][near], object_pose=pose, quality_verified=h["quality_verified"][near])
z["robot_tip_positions_w"] = tips(z)
np.savez(dst / "robot.npz", **z); np.savez(dst / "human.npz", **h)
if not (b / "library/assets").exists(): shutil.copytree(a / "library/assets", b / "library/assets")
digest = [sha256((dst / f"{k}.npz").read_bytes()).hexdigest() for k in ("robot", "human")]
lib = json.loads((a / "library/manifest.json").read_text()); c = dict(next(c for c in lib["clips"] if c["id"] == OLD))
c.update(id=NEW, frames=m, first_time_ns=int(clock[0]), last_time_ns=int(clock[-1]), robot_npz=f"trajectories/{NEW}/robot.npz", human_npz=f"trajectories/{NEW}/human.npz",
         robot_sha256=digest[0], human_sha256=digest[1], source=dict(c["source"], slowed_from=OLD, arm_speed_share=SHARE))
lib.update(clip_count=1, clips=[c]); (b / "library/manifest.json").write_text(json.dumps(lib, indent=1) + "\n")
pins = Path("source/dexgym/tasks/direct/bimanual_hoi_s0/reference/cube_easy_start_20261223_pins.json"); known = json.loads(pins.read_text()); known["clips"][NEW] = [*digest, m]
pins.write_text(json.dumps(known, indent=1) + "\n")
(b / "banks").mkdir(exist_ok=True)
for k in ("train_a", "test", "hard"): shutil.copy2(a / f"banks/{k}.npz", b / f"banks/{k}.npz")
w2 = line(w)
for s in range(2): w2[:, s, 3:] = turn(w[:, s, 3:], False)
P2 = np.stack([np.interp(T, old, c) for c in P.reshape(n, -1).T], 1).reshape(m, *P.shape[1:])
np.savez(b / f"banks/arm_speed_new1{TAG}_low.npz", speed_per_twist=P2.astype(P.dtype), cap_rad_s=table["cap_rad_s"], wrist_ref=w2.astype(table["wrist_ref"].dtype))
np.save(b / "old_frame_of_new.npy", T)
r2 = rate(w2, P2)
print("slowed: %d -> %d frames, %.1f -> %.1f s; peak %.2f, over the cap %.1f %%" % (n, m, n * .02, m * .02, r2.max(), 100 * (r2.max(1) > 1).mean()))
