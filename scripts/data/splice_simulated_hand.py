"""Put the hand motion that physical_retarget.py found into a clip, where the recorded hand cannot move the object.

Only the hand that carries the object is replaced, only inside the window, and as the pose relative to the simulated
object, so that its contacts carry over to the recorded object motion, which stays unchanged.

usage (env.sh sourced with DEXGYM_CUBE1_TIME_STRETCH=1, via host.sh):
  splice_simulated_hand.py LIBRARY CLIP NEW_CLIP SEARCH.npz SIDE STRETCH FIRST LAST [BLEND, default 14 clip frames]
FIRST and LAST are control steps of the search, STRETCH the time stretch it ran with.
"""

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation, Slerp
import torch

from dexgym.tasks.direct.bimanual_hoi_s0.physics.contract import Layout
from dexgym.tasks.direct.bimanual_hoi_s0.reference.cube1 import MOUNT_TO_WRIST_M, MOUNT_TO_WRIST_WXYZ, _fk
from dexgym.tasks.direct.bimanual_hoi_s0.reference.rsi import layout_joint_names
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_reference
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.geometry import HandObjectGeometry

FINGER_RADIUS_M = .0085  # landmark (finger axis) to surface when the finger just touches

library, clip, new, search, side = Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3], Path(sys.argv[4]), sys.argv[5]
stretch, first, last = float(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8])
blend = int(sys.argv[9]) if len(sys.argv) > 9 else 14
hand = ("left", "right").index(side)
_, model, ref, _ = open_reference(library, clip)
layout, n = Layout(model), ref.num_states
q, wrist, obj = (np.array(x, np.float64) for x in (ref.q_ref, ref.wrist_pose_ref, ref.object_pose_ref))
with np.load(search) as z:
    step, sim_q, sim_wrist, sim_obj = z["cursor"].astype(float), z["q"], z["wrist"][:, hand], z["object"]
frames = np.arange(int(np.ceil(max(first, step[0]) / stretch)), int(last / stretch) + 1)
t = frames * stretch

# Hand relative to the simulated object, on the clip clock and smoothed (the search replans every 20 steps).
inverse = Rotation.from_quat(sim_obj[:, 3:]).inv()
position = inverse.apply(sim_wrist[:, :3] - sim_obj[:, :3])
rotation = Slerp(step, inverse * Rotation.from_quat(sim_wrist[:, 3:]))(t)
at = lambda x: gaussian_filter1d(np.stack([np.interp(t, step, c) for c in x.T], -1), 1.5, axis=0, mode="nearest")
position = at(position)
turns = rotation.as_quat()
turns[1:] *= np.where(np.cumprod(np.sign((turns[1:] * turns[:-1]).sum(-1))) < 0, -1., 1.)[:, None]
rotation = Rotation.from_quat(gaussian_filter1d(turns, 1.5, axis=0, mode="nearest"))
fingers = at(sim_q[:, 20 * hand:20 * hand + 20])

# Join the recording inside the window; a window that starts at frame 0 needs no join there.
x = np.clip((frames[-1] - frames) / blend, 0, 1)
if first > 0:
    x = np.minimum(x, np.clip((frames - frames[0]) / blend, 0, 1))
weight = x * x * (3 - 2 * x)
o = Rotation.from_quat(obj[frames, 3:])
old_position = o.inv().apply(wrist[frames, hand, :3] - obj[frames, :3])
old_rotation = o.inv() * Rotation.from_quat(wrist[frames, hand, 3:])
turn = (old_rotation.inv() * rotation).as_rotvec()
new_position = old_position + weight[:, None] * (position - old_position)
new_rotation = old_rotation * Rotation.from_rotvec(weight[:, None] * turn)
wrist[frames, hand, :3] = obj[frames, :3] + o.apply(new_position)
wrist[frames, hand, 3:] = (o * new_rotation).as_quat()
s = slice(20 * hand, 20 * hand + 20)
q[frames, s] = np.clip(q[frames, s] + weight[:, None] * (fingers - q[frames, s]), layout.lower[s], layout.upper[s])
points, depth = _fk(layout, q, wrist, obj)


def push_out(rows, clearance, steps=500):
    """Smallest smooth change of fingers and wrist position over the frames `rows` that keeps every landmark (and the
    middle of every link) `clearance` off the object and the fingers of the hand a finger width apart."""
    geometry, f32 = HandObjectGeometry(model), lambda x: torch.tensor(x, dtype=torch.float32)
    base, low, high = f32(q[rows]), f32(layout.lower), f32(layout.upper)
    goal_wrist, goal_obj = f32(wrist[rows]), f32(obj[rows])
    delta, shift = torch.zeros(len(rows), 20, requires_grad=True), torch.zeros(len(rows), 3, requires_grad=True)
    finger = torch.cat((torch.arange(20) // 4, torch.arange(15) // 3))
    other = finger[:, None] < finger[None]
    with torch.no_grad():  # finger roots are closer than a finger width by construction
        root = geometry.landmarks(base, goal_wrist)[:, hand, 1:]
        link = root.unflatten(1, (5, 4))
        root = torch.cat((root, (link[:, :, 1:] + link[:, :, :-1]).flatten(1, 2) / 2), 1)
        base_gap = torch.cdist(root, root).amax(0)
    optimizer = torch.optim.Adam([dict(params=[delta], lr=.01), dict(params=[shift], lr=.0005)])
    smooth = lambda x: (x[1:] - x[:-1]).square().sum() + 10 * (x[0].square().sum() + x[-1].square().sum())
    for _ in range(steps):
        full = torch.cat((base[:, :s.start], base[:, s] + delta, base[:, s.stop:]), 1).clamp(low, high)
        move = torch.zeros_like(goal_wrist)
        move[:, hand, :3] = shift
        marks = geometry.landmarks(full, goal_wrist + move)[:, hand, 1:]
        link = marks.unflatten(1, (5, 4))
        marks = torch.cat((marks, (link[:, :, 1:] + link[:, :, :-1]).flatten(1, 2) / 2), 1)
        near = geometry.landmark_distances(marks[:, None], goal_obj)[:, 0]
        gap = (marks[:, :, None] - marks[:, None] + 1e-9).norm(dim=-1)[:, other & (base_gap > .012)]
        loss = 1e4 * (clearance - near).clamp_min(0).square().sum() + 1e4 * (.018 - gap).clamp_min(0).square().sum()
        loss = loss + .02 * delta.square().sum() + 20 * shift.square().sum() + .5 * smooth(delta) + 500 * smooth(shift)
        optimizer.zero_grad(); loss.backward(); optimizer.step()
    q[rows, s] = np.clip(q[rows, s] + delta.detach().numpy(), layout.lower[s], layout.upper[s])
    wrist[rows, hand, :3] += shift.detach().numpy()


# Halfway between two grips a finger may cut through the object: push it out to the surface there.
if (depth[frames, :2] > .0022).any():
    deep = frames[(depth[frames, :2] > .0022).any(-1)]
    rows = np.arange(max(frames[0], deep[0] - 8), min(n, deep[-1] + 9))
    print("SPLICE overlap before push-out", round(float(depth[frames, 0].max()) * 1000, 2), "mm, frames", int(rows[0]), int(rows[-1]))
    push_out(rows, FINGER_RADIUS_M)
    points, depth = _fk(layout, q, wrist, obj)

manifest = json.loads((library / "manifest.json").read_text())
entry = next(c for c in manifest["clips"] if c["id"] == clip)
with np.load(library / entry["robot_npz"], allow_pickle=True) as z:
    data = dict(z)
names, order = data["robot_joint_names"].ravel().tolist(), layout_joint_names(layout)
offset = Rotation.from_quat(np.tile(MOUNT_TO_WRIST_WXYZ, (n, 1)), scalar_first=True)
mount = Rotation.from_quat(wrist[..., 3:].reshape(-1, 4)) * offset.inv()
mount_position = wrist[..., :3] - mount.apply(np.tile(MOUNT_TO_WRIST_M, (n, 1))).reshape(n, 2, 3)
data["q_ref"] = q[:, [order.index(name) for name in names]]
data["wrist_pose_ref"] = np.concatenate((mount_position, mount.as_quat(scalar_first=True).reshape(n, 2, 4)), -1)
data["robot_tip_positions_w"] = points[:, :, 4::4]
target = Path("trajectories") / entry["collection"] / new / "robot_reference_50hz.npz"
(library / target).parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(library / target, **data)
clips = [c for c in manifest["clips"] if c["id"] != new]
clips.append(dict(entry, id=new, clip=new.split("/")[1], robot_npz=str(target), source=f"{clip} + {search.name}",
                  robot_sha256=hashlib.sha256((library / target).read_bytes()).hexdigest()))
manifest.update(clips=clips, clip_count=len(clips), frame_count=sum(c["frames"] for c in clips))
(library / "manifest.json").write_text(json.dumps(manifest, indent=1))
speed = lambda a: np.abs(np.diff(a, axis=0)).max() * 50
moved = np.linalg.norm(points[:, hand] - np.array(ref.hand_points_ref)[:, hand], axis=-1)[frames] * 1000
print("SPLICE", dict(frames=[int(frames[0]), int(frames[-1])], hand_moved_mm=[round(float(np.median(moved)), 1), round(float(moved.max()), 1)],
                     depth_max_mm=round(float(depth[frames].max()) * 1000, 2), frames_deeper_2mm=int((depth[frames] > .002).any(-1).sum()),
                     finger_speed_rad_s=[round(speed(np.array(ref.q_ref)[frames][:, s]), 1), round(speed(q[frames][:, s]), 1)],
                     wrist_speed_m_s=[round(speed(np.array(ref.wrist_pose_ref)[frames, hand, :3]), 2), round(speed(wrist[frames, hand, :3]), 2)]))
_, _, check, audit = open_reference(library, new)
print("SPLICE reopened", check.num_states, "tip error", audit["max_source_tip_fk_error_m"])
