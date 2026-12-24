"""New reference of a clip from a run in which a policy really carried the object (record_policy.py).

The object's path stays the recorded one. A hand that works on the object takes the pose it had relative to the object in the
simulated run, so its contacts carry over; a free hand keeps the recorded motion. `finger_squeeze` stores how far the sent finger
commands lay beyond the finger angles, so a policy that adds nothing already sends the commands that held the object.
The result is written on the slowed 50 Hz clock: use it with DEXGYM_CUBE1_TIME_STRETCH=1.

usage (host.sh, env.sh sourced with the time stretch of the run): build_reference.py LIBRARY CLIP RUN.npz NEW_CLIP [--smooth 2]
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as R

from dexgym.tasks.direct.bimanual_hoi_s0.physics.contract import Layout
from dexgym.tasks.direct.bimanual_hoi_s0.reference.cube1 import MOUNT_TO_WRIST_M, MOUNT_TO_WRIST_WXYZ, _fk, time_stretch
from dexgym.tasks.direct.bimanual_hoi_s0.reference.rsi import layout_joint_names
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_reference
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.geometry import HandObjectGeometry
from dexgym.tasks.direct.bimanual_hoi_s0.hand_engagement import HandEngagement, object_credit


def smooth_quaternions(q, sigma):
    q = q.copy()
    q[1:] *= np.where(np.cumprod(np.sign((q[1:] * q[:-1]).sum(-1))) < 0, -1., 1.)[:, None]
    q = gaussian_filter1d(q, sigma, axis=0, mode="nearest")
    return R.from_quat(q)


def write_clip(library, clip, new, layout, q, wrist, obj, human, source, note, squeeze=None):
    """Add a clip on the 50 Hz clock to the library; `source` is the row of the old clip's file each frame comes from."""
    n = len(q)
    points, depth = _fk(layout, q, wrist, obj)

    manifest = json.loads((library / "manifest.json").read_text())
    entry = next(c for c in manifest["clips"] if c["id"] == clip)
    old = np.load(library / entry["robot_npz"])
    names, order = old["robot_joint_names"].ravel().tolist(), layout_joint_names(layout)
    pick = [order.index(name) for name in names]
    offset = R.from_quat(np.tile(MOUNT_TO_WRIST_WXYZ, (n, 1)), scalar_first=True)
    mount = R.from_quat(wrist[..., 3:].reshape(-1, 4)) * offset.inv()
    mount_position = wrist[..., :3] - mount.apply(np.tile(MOUNT_TO_WRIST_M, (n, 1))).reshape(n, 2, 3)
    clock = entry["first_time_ns"] + np.arange(n, dtype=np.int64) * 20_000_000
    data = dict(
        frame_ids=np.arange(n), timestamps_ns=clock, timestamps=np.arange(n) * .02, fps=old["fps"], hand_order=old["hand_order"],
        q_ref=q[:, pick], object_pose_ref=obj[:, [0, 1, 2, 6, 3, 4, 5]],
        wrist_pose_ref=np.concatenate((mount_position, mount.as_quat(scalar_first=True).reshape(n, 2, 4)), -1),
        human_keypoints_w=np.asarray(human, np.float64), robot_tip_positions_w=points[:, :, 4::4],
        robot_joint_names=old["robot_joint_names"], object_asset=old["object_asset"],
        source_frame_ids=old["source_frame_ids"][np.clip(np.rint(source).astype(int), 0, len(old["q_ref"]) - 1)],
        hand_pose_quaternion_order=old["hand_pose_quaternion_order"])
    if squeeze is not None:
        data["finger_squeeze"] = squeeze[:, pick]
    target = Path("trajectories") / entry["collection"] / new / "robot_reference_50hz.npz"
    (library / target).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(library / target, **data)
    clips = [c for c in manifest["clips"] if c["id"] != new]
    clips.append(dict(entry, id=new, clip=new.split("/")[1], frames=n, duration_s=(n - 1) * .02, last_time_ns=int(clock[-1]),
                      robot_npz=str(target), source=note,
                      robot_sha256=hashlib.sha256((library / target).read_bytes()).hexdigest()))
    manifest.update(clips=clips, clip_count=len(clips), frame_count=sum(c["frames"] for c in clips))
    (library / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return points, depth


def main():
    p = argparse.ArgumentParser()
    p.add_argument("library", type=Path); p.add_argument("clip"); p.add_argument("run", type=Path); p.add_argument("new")
    p.add_argument("--smooth", type=float, default=2.)
    a = p.parse_args()
    library = a.library.resolve()
    _, model, ref, _ = open_reference(library, a.clip)
    layout, n = Layout(model), ref.num_states
    with np.load(a.run) as z:
        assert not bool(z["failed"]) and str(z["reference_sha"]) == ref.sha256, "not a complete run of this clip"
        last = np.array([np.flatnonzero(z["cursor"] == c)[-1] if (z["cursor"] == c).any() else -1 for c in range(n)])
        assert (last >= 0).all(), np.flatnonzero(last < 0)
        sim_q, sim_wrist, sim_obj, sent = (z[k][last].astype(np.float64) for k in ("q", "wrist", "object", "q_sent"))
    q, wrist, obj = (np.array(x, np.float64) for x in (ref.q_ref, ref.wrist_pose_ref, ref.object_pose_ref))
    at = lambda x: gaussian_filter1d(x, a.smooth, axis=0, mode="nearest")
    # 1 while the hand works on the object or will within half a second, ramped over the same time
    work = object_credit(HandEngagement(HandObjectGeometry(model), ref, "cpu").weight, 25).numpy().astype(np.float64)
    work = np.clip(gaussian_filter1d(work, 6., axis=0, mode="nearest"), 0, 1)
    o, inverse = R.from_quat(obj[:, 3:]), R.from_quat(sim_obj[:, 3:]).inv()
    squeeze = np.zeros_like(q)
    for h in (0, 1):
        s, w = slice(20 * h, 20 * h + 20), work[:, h:h + 1]
        position = at(inverse.apply(sim_wrist[:, h, :3] - sim_obj[:, :3]))
        rotation = smooth_quaternions((inverse * R.from_quat(sim_wrist[:, h, 3:])).as_quat(), a.smooth)
        old_position, old_rotation = o.inv().apply(wrist[:, h, :3] - obj[:, :3]), o.inv() * R.from_quat(wrist[:, h, 3:])
        turn = (old_rotation.inv() * rotation).as_rotvec()
        wrist[:, h, :3] = obj[:, :3] + o.apply(old_position + w * (position - old_position))
        wrist[:, h, 3:] = (o * old_rotation * R.from_rotvec(w * turn)).as_quat()
        new = q[:, s] + w * (at(sim_q[:, s]) - q[:, s])
        q[:, s] = np.clip(new, np.asarray(layout.lower)[s] + 1e-5, np.asarray(layout.upper)[s] - 1e-5)
        squeeze[:, s] = w * (at(sent[:, s]) - q[:, s])
    points, depth = write_clip(library, a.clip, a.new, layout, q, wrist, obj, ref.hand_points_human, np.arange(n) / time_stretch(),
                               f"{a.clip} x{time_stretch():g} + {a.run.name}", squeeze)
    moved = 1e3 * np.linalg.norm(points - np.array(ref.hand_points_ref), axis=-1).max(-1)
    speed = lambda x: float(np.abs(np.diff(x, axis=0)).max() * 50)
    print("BUILT", a.new, dict(frames=n, depth_max_mm=(1e3 * depth.max(0)).round(2).tolist(), frames_over_2mm=int((depth > .002).any(-1).sum()),
          hand_moved_mm_median=np.median(moved, 0).round(1).tolist(), hand_moved_mm_max=moved.max(0).round(1).tolist(),
          squeeze_rad_p99=round(float(np.percentile(np.abs(squeeze), 99)), 3),
          finger_speed_rad_s=[round(speed(np.array(ref.q_ref)), 1), round(speed(q), 1)]))


if __name__ == "__main__":
    main()
