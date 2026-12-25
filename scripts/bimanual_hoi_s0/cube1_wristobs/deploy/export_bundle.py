"""Freeze one wrist-frame policy (1199 columns) into one .npz that the robot side runs with NumPy only.
usage (TRAJ=new1, via host.sh): export_bundle.py ACTOR.pt OUT.npz
Contents: the network, the reference, the action decoding, hand limits, arm kinematics and hand mounts of the lab model,
and the pose of the reference frame in the lab ("simworld"): yaw 180, frame-0 wrist centre 2 cm forward and 20 cm up
from the Home wrist centre, as in the sim2sim lab and on the robot."""
from dataclasses import asdict
import hashlib, json, os, sys
from pathlib import Path
import mujoco as mj
import numpy as np
import yaml
from dexgym.tasks.direct.bimanual_hoi_s0 import mdp, perception
from dexgym.tasks.direct.bimanual_hoi_s0.physics import Layout
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import load_v1g_actor
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import action_scales_for_saved_contract

LAB_SHA = '16e4c54b2ab4fbb5b135d013b8c1ab13dd452a8844461e7b0d2c87a74038ff25'
PLACE = json.loads(os.environ.get('PLACE', '[180, 0, 0.02, 0.2]'))   # yaw in degrees, then metres from the Home wrist centre: where the task stands (place.py finds one the arms can follow)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
FINGERS = [('thumb', ('cmc_flex', 'cmc_abd', 'mcp', 'ip'))]+[(f, ('mcp_flex', 'mcp_abd', 'pip', 'dip')) for f in ('index_finger', 'middle_finger', 'ring_finger', 'pinky')]
HAND = [f'{s}_{f}_{j}' for s in 'lr' for f, js in FINGERS for j in js]


def tf(p, R):
    T = np.eye(4); T[:3, :3], T[:3, 3] = np.asarray(R).reshape(3, 3), p; return T


def inv(T):
    return tf(-T[:3, :3].T@T[:3, 3], T[:3, :3].T)


def lab_geometry(wrist0):
    home = Path(os.environ.get('LAB_HOME', Path.home()))
    path = home/'dexgym/tools/s0_sim2sim_lab_20261218/lab.xml'
    assert sha(path) == LAB_SHA, 'unexpected lab model'
    m = mj.MjModel.from_xml_path(str(path)); d = mj.MjData(m)
    cfg = yaml.safe_load((home/'teleop_ws/artifacts/cube1_response_v1/sim_cube1_hand22.yaml').read_text())['whole_body_mujoco_driver']['ros__parameters']
    body = lambda n: tf(d.body(n).xpos, d.body(n).xmat)
    # product of exponentials: T_base_wrist(q) = prod exp(S_i q_i) M, screws in the base frame at zero
    arm = [[m.joint(f'Joint{j}_{s}') for j in range(1, 8)] for s in 'LR']
    for j in sum(arm, []): d.qpos[j.qposadr[0]] = 0.
    mj.mj_kinematics(m, d)
    axis, anchor, zero = np.zeros((2, 7, 3)), np.zeros((2, 7, 3)), np.zeros((2, 4, 4))
    for i, s in enumerate('LR'):
        B = inv(body('Base_'+s)); zero[i] = B@body('lr'[i]+'_wrist')
        for k, j in enumerate(arm[i]):
            axis[i, k] = B[:3, :3]@d.xaxis[j.id]; anchor[i, k] = (B@np.r_[d.xanchor[j.id], 1])[:3]
    q = np.asarray(cfg['home_positions_rad'], float)
    for j, v in zip(sum(arm, []), q): d.qpos[j.qposadr[0]] = v
    mj.mj_kinematics(m, d)
    wrists = [body(s+'_wrist') for s in 'lr']; bases = np.stack([body('Base_'+s) for s in 'LR'])
    mounts = []
    for i, s in enumerate('LR'):
        k = m.site('tcp_'+s).id; mounts.append(inv(tf(d.site_xpos[k], d.site_xmat[k]))@wrists[i])
    c, s = np.cos(np.radians(PLACE[0])), np.sin(np.radians(PLACE[0])); yaw = np.diag([-1., -1., 1.]) if PLACE[0] == 180 else np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]]); mid = .5*(wrists[0][:3, 3]+wrists[1][:3, 3])
    return dict(arm_axis=axis, arm_anchor=anchor, arm_zero=zero, base=bases, tcp_from_wrist=np.stack(mounts), home=q,
                world_from_reference=tf(mid-yaw@wrist0[:, :3].mean(0)+np.asarray(PLACE[1:], float), yaw))


def main(actor_path, out):
    actor, meta = load_v1g_actor(Path(actor_path)); action = action_scales_for_saved_contract(meta['physical_identity']['action'])
    _, model, ref, _ = open_cube1_scene(Path(os.environ['LIBRARY']), os.environ['CLIP'], None, Path(os.environ['Q']))
    layout = Layout(model)
    assert [model.joint(int(i)).name for i in layout.joint_ids] == HAND, 'finger order differs from the robot'
    assert mdp.WRIST_OBS and mdp.OBSERVATION_DIM == (1205 if mdp.HAND_BRANCHES else 1199) and mdp.CONTROL_DT == .02 and not action.first_frame_wrist_ramp and action.reference_fallback
    net = [(n, p) for n, p in actor.net.state_dict().items()]
    layers = [k for k in range(len(net)//2)]
    data = {}
    for k in layers:
        data[f'w{k}'], data[f'b{k}'] = net[2*k][1].numpy(), net[2*k+1][1].numpy()
        assert net[2*k][0].endswith('weight') and net[2*k+1][0].endswith('bias')
    if mdp.HAND_BRANCHES:   # one network part per hand; HAND_ROLE: (frames, 3, 2) as the training computed it (take6/mass_exam.py writes it)
        role = np.load(os.environ['HAND_ROLE']); assert role.shape == (len(ref.q_ref), len(mdp.HAND_ROLE_AHEAD), 2)
        data.update(hand_role=role, own=actor.net[0].own.numpy(), cross=actor.net[0].cross.numpy(), order=actor.net[1].order.numpy())
    squeeze = getattr(ref, 'finger_squeeze', None)
    data.update(norm_mean=actor.norm.mean.numpy(), norm_std=actor.norm.std().numpy(),
                q_ref=np.asarray(ref.q_ref, float), wrist_ref=np.asarray(ref.wrist_pose_ref, float), object_ref=np.asarray(ref.object_pose_ref, float),
                finger_squeeze=np.zeros_like(ref.q_ref) if squeeze is None else np.asarray(squeeze, float),
                lower=np.asarray(layout.lower, float), upper=np.asarray(layout.upper, float), finger_range=np.asarray(model.jnt_range[layout.joint_ids], float),
                gravity=np.asarray(model.opt.gravity, float), **lab_geometry(np.asarray(ref.wrist_pose_ref[0], float)))
    info = dict(schema='pose-policy-1', trajectory=os.environ.get('TRAJ', 'new1'), clip=os.environ['CLIP'], run=Path(actor_path).parent.name, iteration=int(meta['iteration']),
                actor=Path(actor_path).name, actor_sha256=sha(actor_path), action=dict(asdict(action), **({} if mdp.FINGER_ROOM == 1. else dict(finger_room=mdp.FINGER_ROOM))), start_hold=mdp.START_HOLD, history=mdp.CAMERA_HISTORY,
                future=list(mdp.WRIST_FUTURE), older_actions=mdp.WRIST_OLDER_ACTIONS, observation=mdp.OBSERVATION_DIM, control_dt=mdp.CONTROL_DT,
                total=int(ref.control_intervals)+mdp.START_HOLD, cube_size=[.05, .05, .10], finger_filter=dict(gain=2/3, dead=.02, abduction=[.31, .2]), lab_sha256=LAB_SHA, placement=PLACE)
    np.savez(out, info=json.dumps(info), **data)
    print(json.dumps(info, indent=1)); print('sha256', sha(out), 'bytes', Path(out).stat().st_size)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
