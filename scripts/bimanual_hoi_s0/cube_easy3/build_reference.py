"""Formal 50 Hz library entry of an easy-start clip: "candidate 3, adjusted" (easy3) or "new 1" (new1), chris 2026-12-23.

Input: the candidate file (hands closed and turned so the cube can be laid in, 0.5 s hold, 1.2 s turn back, then the
recorded motion 1.5x slower).  Its start is a commanded pose: fingers overlap the cube by up to 2.7 mm.  Here the start
is replaced by the pose the physics settles in under that command (fingers, wrists and cube), and the difference is
blended out during the turn, so the reference is a state that can really be reached.
usage (via host.sh): build_reference.py CAND.npz SOURCE_LIBRARY OUTPUT_LIBRARY BASE_LIBRARY [SOURCE_CLIP CLIP FIRST LAST]
BASE_LIBRARY = reference_trajectory_library_v3_20261209 (any pinned clip as a template)
"""
import json
import os
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp

from dexgym.tasks.direct.bimanual_hoi_s0.assets import load_object_asset
from dexgym.tasks.direct.bimanual_hoi_s0.physics.contract import Layout
from dexgym.tasks.direct.bimanual_hoi_s0.physics.native import NativePhysics
from dexgym.tasks.direct.bimanual_hoi_s0.reference import cube1
from dexgym.tasks.direct.bimanual_hoi_s0.reference.loader import world_twist
from dexgym.tasks.direct.bimanual_hoi_s0.reference.rsi import layout_joint_names

SOURCE, CLIP, FIRST, LAST = (*sys.argv[5:7], int(sys.argv[7]), int(sys.argv[8])) if len(sys.argv) > 5 else (
    "b0e54379/000140_000939", "b0e54379/000688_001144_easy", 688, 1144)
EXTRA = int(os.environ.get("EASY_EXTRA_HOLD", 0))  # frame 0 repeated this many more times in front (chris: first learn to keep the cube steady)
HOLD, TURN = 25 + EXTRA, 60  # controls: hold (the candidate builder writes 25), turn back


def smooth(s):
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def main():
    cand, source, out, template = (Path(p).resolve() for p in sys.argv[1:5])
    asset = load_object_asset("cube1")
    model = asset.load_model()
    layout = Layout(model)
    names = layout_joint_names(layout)
    z = np.load(cand)
    q, wrist, obj, src = (z[k].astype(np.float64).copy() for k in ("q", "wrist", "obj", "src"))
    q, wrist, obj, src = (np.concatenate([np.repeat(x[:1], EXTRA, 0), x]) for x in (q, wrist, obj, src))
    lower, upper = np.asarray(layout.lower), np.asarray(layout.upper)
    q = np.clip(q, lower + 1e-5, upper - 1e-5)
    before = cube1._fk(layout, q, wrist, obj)[1]
    print("overlap before: start %.2f mm, whole clip max %s mm, frames over 2 mm %d/%d" % (
        1e3 * before[0].max(), (1e3 * before.max(0)).round(2), (before.max(1) > .002).sum(), len(q)))

    # Settle: command the start pose for 3 s and read where fingers and cube come to rest.
    slippery = asset.load_model()
    slippery.geom_friction *= .22 / .7  # nominal real hand-cube friction (the model's hand geoms have 0.7)
    physics = NativePhysics(slippery)
    base, _ = cube1.load_cube1_reference(template, model, "3456ebf3/002030_002401", (0, 300))
    import dataclasses
    im = cube1._immutable
    n = len(q)
    ts = np.arange(n) * .02

    def reference(q, wrist, obj):
        pts, dep = cube1._fk(layout, q, wrist, obj)
        return dataclasses.replace(
            base, sha256="0" * 64, q_ref=im(q), qd_ref=im(np.zeros_like(q)), wrist_pose_ref=im(wrist),
            wrist_twist_ref=im(np.zeros((n, 2, 6))), object_pose_ref=im(obj), object_twist_ref=im(np.zeros((n, 6))),
            hand_points_ref=im(pts), hand_points_human=im(pts.copy()), native_geometry_peak_depth_m=im(dep),
            timestamps=im(ts), frame_ids=im(np.arange(n)), geometry_valid_mask=im(np.ones(n, bool)), recording="x")

    physics.reset(initial_state=reference(q, wrist, obj).initial_state(0))
    physics.set_finger_targets(q[0]); physics.set_wrist_targets(wrist[0])
    for _ in range(150):
        state = physics.step_control()
    q1, w1, o1 = state.finger_q[0].copy(), state.wrist_pose[0].copy(), state.object_pose[0].copy()
    print("settled: cube moved %.2f mm, turned %.2f deg, speed %.4f; fingers moved max %.3f rad; wrists moved %s mm" % (
        1e3 * np.linalg.norm(o1[:3] - obj[0, :3]),
        np.degrees((R.from_quat(o1[3:]) * R.from_quat(obj[0, 3:]).inv()).magnitude()),
        np.linalg.norm(state.object_twist[0]), np.abs(q1 - q[0]).max(),
        (1e3 * np.linalg.norm(w1[:, :3] - wrist[0, :, :3], axis=1)).round(2)))

    s = np.clip((np.arange(n) - HOLD) / TURN, 0, 1)
    a = 1 - smooth(s)
    q = np.clip(q + a[:, None] * (q1 - q[0]), lower + 1e-5, upper - 1e-5)

    def blend(path, target):
        dr = (R.from_quat(target[3:]) * R.from_quat(path[0, 3:]).inv()).as_rotvec()
        return np.concatenate((path[:, :3] + a[:, None] * (target[:3] - path[0, :3]),
                               (R.from_rotvec(a[:, None] * dr) * R.from_quat(path[:, 3:])).as_quat()), 1)
    obj = blend(obj, o1)
    wrist = np.stack([blend(wrist[:, k], w1[k]) for k in range(2)], 1)
    obj, wrist = cube1._pose(obj[:, :3], obj[:, 3:]), cube1._pose(wrist[..., :3], wrist[..., 3:])
    points, after = cube1._fk(layout, q, wrist, obj)
    print("overlap after: start %.2f mm, whole clip max %s mm, frames over 2 mm %d/%d: %s" % (
        1e3 * after[0].max(), (1e3 * after.max(0)).round(2), (after.max(1) > .002).sum(), n,
        np.flatnonzero(after.max(1) > .002).tolist()[:60]))
    tw, ot = world_twist(wrist, ts), world_twist(obj, ts)
    print("peak speeds: cube %.2f m/s %.0f deg/s, wrists %.2f m/s %.0f deg/s, fingers %.1f rad/s" % (
        np.linalg.norm(ot[:, :3], axis=1).max(), np.degrees(np.linalg.norm(ot[:, 3:], axis=1).max()),
        np.linalg.norm(tw[..., :3], axis=-1).max(), np.degrees(np.linalg.norm(tw[..., 3:], axis=-1).max()),
        np.abs(np.gradient(q, ts, axis=0)).max()))

    # Archives in the cube library layout (mount pose WXYZ, camera-frame human object pose).
    lib = json.loads((source / "manifest.json").read_text())
    entry = next(c for c in lib["clips"] if c["id"] == SOURCE)
    robot, human = np.load(source / entry["robot_npz"]), np.load(source / entry["human_npz"])
    rnames = robot["robot_joint_names"].ravel().tolist()
    order = [names.index(x) for x in rnames]
    offset = R.from_quat(cube1.MOUNT_TO_WRIST_WXYZ, scalar_first=True)
    mount = np.zeros((n, 2, 7))
    for k in range(2):
        basis = R.from_quat(wrist[:, k, 3:]) * offset[k].inv()
        mount[:, k, :3] = wrist[:, k, :3] - basis.apply(cube1.MOUNT_TO_WRIST_M[k])
        mount[:, k, 3:] = basis.as_quat(scalar_first=True)
    frames = np.arange(robot["object_pose_ref"].shape[0])
    rec = robot["object_pose_ref"]
    rec_p = np.stack([np.interp(src, frames, rec[:, j]) for j in range(3)], 1)
    rec_r = Slerp(frames, R.from_quat(rec[:, 3:], scalar_first=True))(src)
    keys = robot["human_keypoints_w"].reshape(len(frames), -1)
    keys = np.stack([np.interp(src, frames, c) for c in keys.T], 1).reshape(n, 42, 3)
    turn = R.from_quat(obj[:, 3:]) * rec_r.inv()  # the human hand keeps its recorded pose relative to the cube
    keys = np.einsum("nij,nkj->nki", turn.as_matrix(), keys - rec_p[:, None]) + obj[:, None, :3]
    nearest = robot["source_frame_ids"][np.rint(src).astype(int)]
    clock = int(entry["first_time_ns"]) + np.arange(n, dtype=np.int64) * 20_000_000
    human_pose = np.tile(np.eye(4), (n, 1, 1))
    human_pose[:, :3, :3] = cube1.CAMERA_TO_WORLD.T @ R.from_quat(obj[:, 3:]).as_matrix()
    human_pose[:, :3, 3] = obj[:, :3] @ cube1.CAMERA_TO_WORLD
    folder = out / "trajectories" / CLIP
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "robot.npz", frame_ids=np.arange(n), timestamps_ns=clock, timestamps=ts, fps=np.float64(50),
             hand_order=robot["hand_order"], q_ref=q[:, order], wrist_pose_ref=mount,
             object_pose_ref=obj[:, [0, 1, 2, 6, 3, 4, 5]], human_keypoints_w=keys.reshape(n, 2, 21, 3),
             robot_tip_positions_w=points[:, :, 4::4], robot_joint_names=robot["robot_joint_names"],
             source_frame_ids=nearest, object_asset=robot["object_asset"],
             hand_pose_quaternion_order=robot["hand_pose_quaternion_order"])
    np.savez(folder / "human.npz", hand_order=human["hand_order"], fps=np.float64(50), frame_ids=np.arange(n),
             timestamps=clock, nearest_source_frame_id=nearest, object_pose=human_pose,
             quality_verified=human["quality_verified"][np.rint(src).astype(int)])
    if not (out / "assets").exists():
        import shutil
        shutil.copytree(source / "assets", out / "assets")
    digest = {k: sha256((folder / f"{k}.npz").read_bytes()).hexdigest() for k in ("robot", "human")}
    schema = "cube_easy_start_20261223"
    (out / "manifest.json").write_text(json.dumps(dict(
        schema_version=schema, fps=50, time_step_ns=20_000_000, robot=lib["robot"], object_asset=lib["object_asset"],
        clip_count=1, clips=[dict(id=CLIP, frames=n, first_time_ns=int(clock[0]), last_time_ns=int(clock[-1]),
                                  robot_npz=f"trajectories/{CLIP}/robot.npz", human_npz=f"trajectories/{CLIP}/human.npz",
                                  robot_sha256=digest["robot"], human_sha256=digest["human"],
                                  source=dict(clip=SOURCE, first=FIRST, last=LAST, time_stretch=1.5, hold=HOLD, turn=TURN))]),
        indent=1) + "\n")
    pins = Path(cube1.__file__).with_name("cube_easy_start_20261223_pins.json")
    known = json.loads(pins.read_text())["clips"] if pins.exists() else {}
    known[CLIP] = [digest["robot"], digest["human"], n]
    pins.write_text(json.dumps(dict(schema_version=schema, clips=known), indent=1) + "\n")
    print("written", folder, n, "frames; pins", pins)


main()
