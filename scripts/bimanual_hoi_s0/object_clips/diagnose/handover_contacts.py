"""Hand-over: per frame, contacts of each hand with the bottle and drift of the bottle inside the right hand, completed against dropped cases."""
import json, sys, numpy as np, mujoco, os
from pathlib import Path
from scipy.spatial.transform import Rotation as R
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_reference
from dexgym.tasks.direct.bimanual_hoi_s0.physics.contract import Layout
from dexgym.tasks.direct.bimanual_hoi_s0.physics.wrist_control import xyzw_to_wxyz
a, model, ref, _ = open_reference(Path(sys.argv[1]), sys.argv[2])
lay = Layout(model); d = mujoco.MjData(model); side = np.asarray(lay.hand_side); og = set(lay.object_geom_ids)
print("object mass", model.body_subtreemass[model.geom_bodyid[list(og)[0]]])
def analyse(q, w, o):
    d.qpos[lay.finger_qpos] = q; d.qpos[lay.wrist_qpos] = xyzw_to_wxyz(w); d.qpos[lay.object_qpos] = xyzw_to_wxyz(o)
    mujoco.mj_kinematics(model, d); mujoco.mj_comPos(model, d); mujoco.mj_collision(model, d)
    bodies = [set(), set()]; depth = [0., 0.]
    for c in d.contact:
        for x, y in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
            if x in og and side[y] >= 0 and c.dist < .0005:
                s = int(side[y]); bodies[s].add(mujoco.mj_id2name(model, 1, model.geom_bodyid[y])); depth[s] = max(depth[s], -c.dist * 1000)
    rel = [(R.from_quat(w[s][3:]).inv() * R.from_quat(o[3:]), R.from_quat(w[s][3:]).inv().apply(o[:3] - w[s][:3])) for s in (0, 1)]
    return [len(b) for b in bodies], depth, rel, bodies
t = Path(sys.argv[3])
names = [mujoco.mj_id2name(model, 3, j) for j in lay.joint_ids[:20]] if hasattr(lay, "joint_ids") else range(20)
def gap(q, w, o):
    """Smallest signed distance of the left hand to the bottle (mm) and the finger that has it."""
    d.qpos[lay.finger_qpos] = q; d.qpos[lay.wrist_qpos] = xyzw_to_wxyz(w); d.qpos[lay.object_qpos] = xyzw_to_wxyz(o)
    mujoco.mj_kinematics(model, d); best = (99, ""); ft = np.zeros(6)
    for g in np.flatnonzero(side == 0):
        if model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0: continue
        for k in og:
            v = mujoco.mj_geomDistance(model, d, int(g), int(k), .05, ft) * 1000
            if v < best[0]: best = (v, mujoco.mj_id2name(model, 1, model.geom_bodyid[g]))
    return best

files = sorted((t / "traces").glob("*.npz")); ends = {f.stem: int(np.load(f)["frame_index"][-1]) for f in files}
bad = [k for k, e in ends.items() if 430 <= e < 500]; print("ends", ends); 
pick = [k for k in ends if ends[k] > 690][:2] + bad[:4]
Z = {k: np.load(t / "traces" / f"{k}.npz") for k in pick}
for f in list(range(396, 432, 6)) + list(range(432, 462, 4)):
    line = f"{f} REF gap {gap(ref.q_ref[f], ref.wrist_pose_ref[f], ref.object_pose_ref[f])[0]:5.1f} |"
    for k, z in Z.items():
        i = np.flatnonzero(z["frame_index"] == f)
        if len(i):
            i = i[0]; q, w, o = z["actual_finger_q"][i], z["actual_wrist_pose"][i], z["actual_object_pose"][i]
            n, dep, rel, b = analyse(q, w, o)
            e = np.degrees(q[:20] - ref.q_ref[f][:20])
            line += f" #{k}{'ok' if ends[k] > 690 else 'BAD'} L{n[0]} R{n[1]} {gap(q, w, o)[0]:5.1f} {','.join(sorted(x[2:8] for x in b[0]))[:20]:20s} e{np.abs(e).max():3.0f}@{int(np.abs(e).argmax()):2d} o{np.linalg.norm(o[:3]-ref.object_pose_ref[f][:3])*1000:3.0f}|"
    print(line)
