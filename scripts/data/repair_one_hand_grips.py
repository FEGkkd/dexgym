"""Rebuild the hand motion of a clip around grips that hold the object in simulation.

While one hand carries a rigid object the hand cannot slide on it, but a reconstructed reference does (hand error is
centimetres). For each hand this keeps ONE grip, taken from grasp_search.py, fixed to the object from before the
object is lifted (or the other hand lets go) until it is put down (or the other hand has it): the open hand reaches
the grip pose, closes, holds, opens and leaves. The recorded object motion is kept, except that it rests exactly on the
table before the lift and after the put-down.

usage (env.sh sourced with DEXGYM_CUBE1_TIME_STRETCH=1, via host.sh):
  repair_one_hand_grips.py LIBRARY CLIP NEW_CLIP PLAN.json
PLAN.json: {"rest": [[first, last], ...], "hands": {"left": {"grip": "file.json", "frame": 145, "reach": [5, 35],
  "close": [38, 55], "open": [286, 294], "leave": [288, 315], "retreat_mm": 0}, "right": {...}}} in clip frames.
"""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation, Slerp
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.physics.contract import Layout
from dexgym.tasks.direct.bimanual_hoi_s0.reference.cube1 import MOUNT_TO_WRIST_M, MOUNT_TO_WRIST_WXYZ, _fk
from dexgym.tasks.direct.bimanual_hoi_s0.sim_batch import ObjectSurface
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_reference
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.geometry import HandObjectGeometry
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.mesh_distance import MeshSignedDistance

TOUCH_DEPTH_M = .0008  # hand-object overlap of the reference grip
OPEN_CLEARANCE_M = .022  # landmark to surface; a landmark sits about 9 mm inside the finger


def smooth(t, first, last):
    x = np.clip((t - first) / max(1, last - first), 0, 1)
    return x * x * (3 - 2 * x)


def relative(obj, wrist):
    inverse = Rotation.from_quat(obj[..., 3:]).inv()
    return inverse.apply(wrist[..., :3] - obj[..., :3]), inverse * Rotation.from_quat(wrist[..., 3:])


def blend(a, b, w):
    """Pose b weighted against pose a, both (position, Rotation)."""
    turn = (a[1].inv() * b[1]).as_rotvec()
    return a[0] + w[:, None] * (b[0] - a[0]), a[1] * Rotation.from_rotvec(w[:, None] * turn)


def open_fingers(geometry, layout, q, wrist, obj, hand):
    """The nearest finger pose with every landmark of the hand OPEN_CLEARANCE_M away from the object."""
    ids = slice(20 * hand, 20 * hand + 20)
    base = torch.tensor(q, dtype=torch.float32)
    delta = torch.zeros(20, requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=.02)
    low, high = (torch.tensor(x, dtype=torch.float32) for x in (layout.lower, layout.upper))
    for _ in range(300):
        moved = base.clone()
        moved = torch.cat((base[:ids.start], base[ids] + delta, base[ids.stop:])).clamp(low, high)
        points = geometry.landmarks(moved[None], torch.tensor(wrist, dtype=torch.float32)[None])
        distance = geometry.landmark_distances(points, torch.tensor(obj, dtype=torch.float32)[None])[0, hand, 1:]
        loss = 1e4 * (OPEN_CLEARANCE_M - distance).clamp_min(0).square().sum() + .02 * delta.square().sum()
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    print(f"  open hand {hand}: closest landmark {float(distance.detach().min()) * 1000:.0f} mm, "
          f"largest joint change {float(delta.detach().abs().max()):.2f} rad")
    return moved.detach().numpy()[ids]


def main():
    library, clip, new_clip, plan_path = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3], Path(sys.argv[4])
    plan = json.loads(plan_path.read_text())
    asset, model, ref, audit = open_reference(library, clip)
    if audit["time_stretch"] != 1:
        raise ValueError("Set DEXGYM_CUBE1_TIME_STRETCH=1: the plan uses clip frames")
    layout = Layout(model, object_asset=asset)
    surface = ObjectSurface(model, layout, torch.device("cpu"))
    geometry = HandObjectGeometry(model, mesh_distance=MeshSignedDistance(surface, spacing_m=.002, padding_m=.04))
    q, wrist, obj = (np.array(x) for x in (ref.q_ref, ref.wrist_pose_ref, ref.object_pose_ref))
    n, t = len(q), np.arange(len(q))
    original = obj.copy()
    mesh = int(model.geom_dataid[layout.object_visual_geom_id])
    vertices = model.mesh_vert[model.mesh_vertadr[mesh]:][:model.mesh_vertnum[mesh]]
    vertices = (Rotation.from_quat(model.geom_quat[layout.object_visual_geom_id], scalar_first=True).apply(vertices)
                + model.geom_pos[layout.object_visual_geom_id])
    for first, last in plan["rest"]:
        rows = obj[first:last + 1]
        rest = np.r_[np.median(rows[:, :3], 0), Rotation.from_quat(rows[:, 3:]).mean().as_quat()]
        rest[2] = -Rotation.from_quat(rest[3:]).apply(vertices)[:, 2].min()
        # Blend over 8 frames where the interval meets the motion.
        w = (1. if first == 0 else smooth(t, first - 8, first)) * (1. if last == n - 1 else 1 - smooth(t, last, last + 8))
        p, r = blend((obj[:, :3], Rotation.from_quat(obj[:, 3:])),
                     (np.tile(rest[:3], (n, 1)), Rotation.from_quat(np.tile(rest[3:], (n, 1)))), w * np.ones(n))
        obj = np.c_[p, r.as_quat()]
    for h, side in enumerate(("left", "right")):
        if side not in plan["hands"]:
            continue
        spec = plan["hands"][side]
        rows = json.loads((plan_path.parent / spec["grip"]).read_text())["rows"]
        grip = next(row for row in rows if row["frame"] == spec["frame"])
        if not grip["holds"]:
            raise ValueError(f"The {side} grip at frame {spec['frame']} did not hold")
        held_q, held_wrist, held_obj = (np.asarray(grip[f"held_{k}"]) for k in ("q", "wrist", "object"))
        grip_p, grip_r = relative(held_obj, held_wrist[h])
        closed = np.clip(held_q, layout.lower, layout.upper)[20 * h:20 * h + 20]
        opened = open_fingers(geometry, layout, np.clip(held_q, layout.lower, layout.upper), held_wrist, held_obj, h)
        # The settled hand presses into the compliant contact; ease it to a touching pose (the squeeze is the policy's).
        for ease in np.linspace(0, .5, 26):
            touching = np.clip(held_q, layout.lower, layout.upper)
            touching[20 * h:20 * h + 20] = closed + ease * (opened - closed)
            both = np.stack([held_wrist[0], held_wrist[1]])
            both[1 - h, :3] += 1.  # the other hand does not count
            if _fk(layout, touching[None], both[None], held_obj[None])[1][0, 0] <= TOUCH_DEPTH_M:
                break
        else:
            raise ValueError(f"The {side} grip cannot be eased to {TOUCH_DEPTH_M * 1000:.1f} mm contact depth")
        print(f"  eased by {ease:.2f} of the opening")
        closed = touching[20 * h:20 * h + 20].copy()
        # Wrist: recorded path relative to the object -> grip pose -> (retreat) -> recorded path.
        p, r = relative(original, wrist[:, h])
        if spec.get("retreat_mm"):
            away = grip_p * np.array(spec.get("retreat_axes", [1, 1, 1]))
            leave_p = grip_p + away / np.linalg.norm(away) * spec["retreat_mm"] / 1000
            after = np.tile(leave_p, (n, 1)), Rotation.from_quat(np.tile(grip_r.as_quat(), (n, 1)))
        else:
            after = p, r
        fixed = np.tile(grip_p, (n, 1)), Rotation.from_quat(np.tile(grip_r.as_quat(), (n, 1)))
        before = blend((p, r), fixed, smooth(t, *spec["reach"]))
        path = blend(before, after, smooth(t, *spec["leave"]))
        rotation = Rotation.from_quat(obj[:, 3:])
        wrist[:, h] = np.c_[obj[:, :3] + rotation.apply(path[0]), (rotation * path[1]).as_quat()]
        # Fingers: recorded -> open during the reach -> grip -> open -> recorded.
        recorded = q[:, 20 * h:20 * h + 20].copy()
        fingers = recorded + smooth(t, spec["reach"][0], spec["reach"][0] + .7 * np.diff(spec["reach"])[0])[:, None] * (opened - recorded)
        fingers += smooth(t, *spec["close"])[:, None] * (closed - fingers)
        if spec.get("open"):  # otherwise the recorded fingers take over directly, e.g. a put-down that rolls the hand
            fingers += smooth(t, *spec["open"])[:, None] * (opened - fingers)
        if not spec.get("retreat_mm"):
            fingers += smooth(t, *spec["leave"])[:, None] * (recorded - fingers)
        q[:, 20 * h:20 * h + 20] = fingers
        print(side, "grip frame", spec["frame"], "relative position mm", (grip_p * 1000).round())
    q = np.clip(q, np.asarray(layout.lower) + 1e-4, np.asarray(layout.upper) - 1e-4)  # start states must lie inside the limits
    points, depth = _fk(layout, q, wrist, obj)
    print("max depth mm object/self/hands", (depth.max(0) * 1000).round(2), "frames over 2 mm",
          [np.flatnonzero(depth[:, k] > .002).tolist()[:40] for k in range(3)])
    print("lowest landmark mm", (points[..., 2].min((1, 2)).min() * 1000).round(1), "at", int(points[..., 2].min((1, 2)).argmin()))
    speed = np.linalg.norm(np.diff(wrist[..., :3], axis=0), axis=-1) * 50000
    print("max wrist speed mm/s", speed.max(0).round(), "at", speed.argmax(0), "max joint speed deg/s",
          round(float(np.degrees(np.abs(np.diff(q, axis=0)).max()) * 50)))

    manifest = json.loads((library / "manifest.json").read_text())
    source = next(entry for entry in manifest["clips"] if entry["id"] == clip)
    folder = library / "clips" / new_clip
    folder.mkdir(parents=True, exist_ok=True)
    basis = Rotation.from_quat(wrist[..., 3:].reshape(-1, 4)) * Rotation.from_quat(
        np.tile(MOUNT_TO_WRIST_WXYZ, (n, 1)), scalar_first=True).inv()
    mount = np.concatenate((wrist[..., :3] - basis.apply(np.tile(MOUNT_TO_WRIST_M, (n, 1))).reshape(n, 2, 3),
                            basis.as_quat(scalar_first=True).reshape(n, 2, 4)), -1)
    with np.load(library / source["robot_npz"]) as archive:
        robot = {k: archive[k] for k in archive.files}
    names = robot["robot_joint_names"].ravel().tolist()
    order = [list(ref.joint_names).index(name) for name in names]
    robot = {k: robot[k] for k in ("frame_ids", "timestamps_ns", "timestamps", "fps", "hand_order", "human_keypoints_w",
                                   "robot_joint_names", "source_frame_ids", "object_asset", "hand_pose_quaternion_order")}
    robot.update(q_ref=q[:, order], wrist_pose_ref=mount, object_pose_ref=obj[:, [0, 1, 2, 6, 3, 4, 5]],
                 robot_tip_positions_w=points[:, :, 4::4])
    target = folder / "robot.npz"
    np.savez_compressed(target, **robot)
    entry = dict(source, id=new_clip, robot_npz=str(target.relative_to(library)), repaired_from=clip, repair_plan=plan,
                 robot_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                 # Resting intervals are snapped to the table, so the object may differ this much from the recording.
                 object_edit_max_m=float(np.abs(obj[:, :3] - original[:, :3]).max() + 1e-6),
                 object_edit_max_rad=float((Rotation.from_quat(obj[:, 3:]) * Rotation.from_quat(original[:, 3:]).inv())
                                           .magnitude().max() + 1e-6))
    manifest["clips"] = [c for c in manifest["clips"] if c["id"] != new_clip] + [entry]
    (library / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print("object edit max mm / deg", round(entry["object_edit_max_m"] * 1000, 1),
          round(np.degrees(entry["object_edit_max_rad"]), 1))


if __name__ == "__main__":
    main()
