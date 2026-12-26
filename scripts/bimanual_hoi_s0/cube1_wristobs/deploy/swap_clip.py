"""Another clip's reference in an existing robot package: swap_clip.py BASE.npz OUT.npz (TRAJ of the new clip in the environment, via remote.sh and host.sh).
Only for clips whose frame 0 is the same (the pose of the reference in the robot's workspace is taken over from BASE): checked here.  Used for new1s, the slowed new1."""
import json, os, sys, numpy as np
from pathlib import Path
from dexgym.tasks.direct.bimanual_hoi_s0 import mdp
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
z = np.load(sys.argv[1]); d = {k: z[k] for k in z.files if k != 'info'}; info = json.loads(str(z['info']))
_, _, ref, _ = open_cube1_scene(Path(os.environ['LIBRARY']), os.environ['CLIP'], None, Path(os.environ['Q'])); squeeze = getattr(ref, 'finger_squeeze', None)
new = dict(q_ref=np.asarray(ref.q_ref, float), wrist_ref=np.asarray(ref.wrist_pose_ref, float), object_ref=np.asarray(ref.object_pose_ref, float)); new['finger_squeeze'] = np.zeros_like(new['q_ref']) if squeeze is None else np.asarray(squeeze, float)
gap = {k: float(np.abs(new[k][0]-d[k][0]).max()) for k in new}; assert max(gap.values()) < 1e-6, gap
same = {k: d[k].shape == new[k].shape and float(np.abs(new[k]-d[k]).max()) for k in new}
d.update(new); info.update(trajectory=os.environ['TRAJ'], clip=os.environ['CLIP'], total=int(ref.control_intervals)+mdp.START_HOLD)
np.savez(sys.argv[2], info=json.dumps(info), **d); print('frame 0 differs by', gap, '| whole reference differs by', same, '| controls', info['total'], os.environ['CLIP'])
