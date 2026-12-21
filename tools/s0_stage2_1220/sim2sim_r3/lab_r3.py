"""Offline-only R3 on the independent Marvin/Wuji plant. No ROS or robot driver."""
import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation as Rot, Slerp

from dexgym.tasks.direct.bimanual_hoi_s0.mdp import (advance, commit_history, decode_action, held, next_goal_index,
                                                    object_errors, reset_history, reset_progress)
from dexgym.tasks.direct.bimanual_hoi_s0.perception import Perception
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
from dexgym.tasks.direct.bimanual_hoi_s0 import mdp
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import REWARD_CONFIG, action_scales_for_saved_contract
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_evaluate import _make_env

CONTROL_DT, TICK = .02, .004


def load_replay_tool(ws):
    path = ws / "tools/policy_action_replay/replay_policy_actions.py"
    spec = importlib.util.spec_from_file_location("replay_policy_actions", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module



import time
from dataclasses import replace
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from r3policy import Deploy,features,SHA
from r3camera import Camera
def plant_with_cube(rp, model_path, sim_cfg, response, hand_friction, ghost=False, extra_delay=0.):
    assert not ghost
    p=rp.Plant(model_path,sim_cfg,response,extra_delay)
    assert p.m.nq==61 and p.m.nu==54 and p.m.joint('cube1_free').qposadr[0]==54
    assert p.gain_mismatch is not None and p.gain_mismatch<1e-8
    ids=[i for i in range(p.m.ngeom) if p.m.geom(i).name.startswith(('l_','r_')) or p.m.body(p.m.geom_bodyid[i]).name.startswith(('l_','r_'))]
    assert ids and hand_friction==.22
    print('hand geoms',len(ids),np.unique(p.m.geom_friction[ids,0]))
    p.m.geom_friction[ids,0]=hand_friction
    return p

def tf(p, R):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def inv(T):
    return tf(-T[:3, :3].T @ T[:3, 3], T[:3, :3].T)


def pose7(T):
    return np.concatenate([T[:3, 3], Rot.from_matrix(T[:3, :3]).as_quat()])


def matrix(pose):
    return tf(pose[:3], Rot.from_quat(pose[3:]).as_matrix())



def main():
    T=here.parents[1]
    ap=argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('--mode',choices=['normal','busy','load'],default='load')
    ap.add_argument('--seed',type=int,default=1000)
    ap.add_argument('--steps',type=int,default=944)
    ap.add_argument('--offset-mm',type=float,default=0.)
    args=ap.parse_args()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and not torch.cuda.is_available()
    assert 1<=args.steps<=944 and args.name.isidentifier()
    args.out=here/args.name
    args.out.mkdir(exist_ok=False)
    args.model=T/'s0_sim2sim_lab_20261218/lab.xml'
    assert hashlib.sha256(args.model.read_bytes()).hexdigest()=='16e4c54b2ab4fbb5b135d013b8c1ab13dd452a8844461e7b0d2c87a74038ff25'
    args.teleop_ws=Path.home()/'teleop_ws'
    args.bridge_lib=T.parents[0]/'worktrees/cube1-single-traj/artifacts/cube1_v3/sim2sim_08500_20261212/build/libteleop_core_bridge.so'
    args.qualification=Path(os.environ['Q'])
    args.library=Path(os.environ['LIBRARY'])
    args.clip=os.environ['CLIP']
    args.video=False;args.hand_friction=.22;args.arm_delay=0.
    args.finger_kp_scale=args.finger_kd_scale=1.
    args.lbase_from_rbase=None;args.rbase_error_mm=args.rbase_error_deg=[0.,0.,0.]
    args.compensation='full';args.offset=[0.,.02,.20];args.lead_in=4.;args.settle=1.5
    args.cube_offset_mm=[args.offset_mm,0.,0.];args.cube_rotvec_deg=[0.,0.,0.]
    torch.set_num_threads(1)
    net=Deploy(here.parent/'cloud/L4_D_s1000/L4_R3.student.pt')
    print('Student ready',args.name,flush=True)
    # ---------------- robot side (teleop repository)
    rp = load_replay_tool(args.teleop_ws)
    teleop = args.teleop_ws / "src/whole_body_teleop/config"
    params = rp.field_profile(args.out / "field_profile.txt",
                              [teleop / "real_full.yaml", teleop / "manimux_position_real_no_head.yaml"])
    bridge = rp.Bridge(args.bridge_lib, args.out / "field_profile.txt")
    baseline=Path.home()/'teleop_ws/artifacts/cube1_response_v1'
    sim_cfg=yaml.safe_load((baseline/'sim_cube1_hand22.yaml').read_text())['whole_body_mujoco_driver']['ros__parameters']
    sim_cfg['model_path']=str(args.model)
    response=json.loads((baseline/'response_alignment.json').read_text())
    plant = plant_with_cube(rp, args.model, sim_cfg, response, args.hand_friction, ghost=args.video,
                            extra_delay=args.arm_delay)
    m, d = plant.m, plant.d
    cube_body = m.body("cube1").id
    cube_qpos = m.jnt_qposadr[m.joint("cube1_free").id]
    cube_dof = m.jnt_dofadr[m.joint("cube1_free").id]
    hand_dof = np.array([m.jnt_dofadr[m.joint(n).id] for n in rp.HAND_JOINTS])
    for a in plant.hand_act:  # position servos: gain kp, bias (0, -kp, -kd)
        m.actuator_gainprm[a, 0] *= args.finger_kp_scale
        m.actuator_biasprm[a, 1] *= args.finger_kp_scale
        m.actuator_biasprm[a, 2] *= args.finger_kd_scale
    robot_dofs = np.concatenate([plant.arm_dof, hand_dof])

    def advance_plant(self, t0, duration):  # the teleop plant's advance, with the chosen gravity compensation
        n = int(round(duration / m.opt.timestep))
        for k in range(n):
            t = t0 + (k + 1) * m.opt.timestep
            desired = np.empty(14)
            for j in range(14):
                cutoff, cmd = t - self.delay[j], self.history[0][1]
                for stamp, c in reversed(self.history):
                    if stamp <= cutoff:
                        cmd = c
                        break
                desired[j] = cmd[j]
            a = np.where(self.filt > 0, 1 - np.exp(-m.opt.timestep / np.maximum(self.filt, 1e-12)), 1.)
            self.filtered += a * (desired - self.filtered)
            d.ctrl[self.arm_act] = self.filtered
            d.ctrl[self.hand_act] = self.hand_cmd
            mujoco.mj_forward(m, d)
            d.qfrc_applied[:] = 0
            idx = robot_dofs if args.compensation == "full" else self.arm_dof
            d.qfrc_applied[idx] = d.qfrc_bias[idx]
            mujoco.mj_step(m, d)
        keep = max(self.delay) + 0.05
        while len(self.history) > 2 and self.history[1][0] < t0 + duration - keep:
            self.history.pop(0)

    plant.advance = advance_plant.__get__(plant)

    plant.reset(plant.home_arm, plant.home_hand)
    d.qpos[cube_qpos:cube_qpos + 3] = (0, 2, .5)
    mujoco.mj_forward(m, d)
    W_base = plant.poses(plant.base_ids)  # simulator truth
    home_wrist = plant.poses(plant.wrist_ids)
    tcp_home = plant.site_poses(plant.tcp_site_ids)
    tcp_to_wrist = [inv(tcp_home[s]) @ home_wrist[s] for s in range(2)]
    wrist_to_tcp = [inv(x) for x in tcp_to_wrist]
    Lbase_from_Rbase = (np.asarray(json.loads(args.lbase_from_rbase.read_text())) if args.lbase_from_rbase
                        else inv(W_base[0]) @ W_base[1])
    calibration_error = tf(np.asarray(args.rbase_error_mm) / 1000, Rot.from_rotvec(np.radians(args.rbase_error_deg)).as_matrix())
    Lbase_from_base = [np.eye(4), Lbase_from_Rbase @ calibration_error]  # what the deployment believes
    W_Lbase = W_base[0]

    # ---------------- DexGym side
    asset, model, reference, starts = open_cube1_scene(args.library, args.clip, None, args.qualification)

    action_config=action_scales_for_saved_contract(json.loads((here/'action.json').read_text()))
    controls=reference.control_intervals
    K=0
    env = _make_env(model, reference, starts, "cpu", controls, reward_config=REWARD_CONFIG,
                    action_config=action_config)
    env.perception = Perception()

    env.perception.scale=env.perception.arm_scale=0.
    env.reset(frames=0)
    dex_joints = [model.joint(int(j)).name for j in env.batch.layout.joint_ids]
    if dex_joints != rp.HAND_JOINTS:
        raise RuntimeError(f"Finger order differs: {dex_joints[:4]} vs {rp.HAND_JOINTS[:4]}")

    # placement: reference frame in the robot world, then expressed from the left base
    wrist0 = reference.wrist_pose_ref[0]
    Ryaw = Rot.from_euler("z", 180, degrees=True).as_matrix()
    home_mid = .5 * (home_wrist[0][:3, 3] + home_wrist[1][:3, 3])
    W_ref = tf(home_mid - Ryaw @ wrist0[:, :3].mean(0) + np.asarray(args.offset), Ryaw)
    Lbase_ref = inv(W_Lbase) @ W_ref
    ref_Lbase = inv(Lbase_ref)

    def wrists_in_ref(q_arm):
        out = []
        for s in range(2):
            tcp = np.vstack([bridge.fk(s, q_arm[7 * s:7 * s + 7]), [0, 0, 0, 1]])
            out.append(ref_Lbase @ Lbase_from_base[s] @ tcp @ tcp_to_wrist[s])
        return out

    def tcp_targets(ref_wrists):  # reference-frame wrist poses -> TCP target in each own base (2x3x4)
        return np.stack([(inv(Lbase_from_base[s]) @ Lbase_ref @ ref_wrists[s] @ wrist_to_tcp[s])[:3]
                         for s in range(2)])


    limits=env.model.jnt_range[np.asarray(env.batch.layout.joint_ids)]
    mask=torch.ones(1,dtype=torch.bool)
    previous=None
    def fk_state(arm_q,hand_q):
        nonlocal previous
        w=torch.tensor(np.stack([pose7(a) for a in wrists_in_ref(arm_q)]),dtype=torch.float32)[None]
        q=torch.tensor(hand_q,dtype=torch.float32)[None]
        qlast,wlast=previous if previous is not None else (q,w)
        qd=(q-qlast)/CONTROL_DT
        twist=mdp.trajectory_twist(wlast,w)
        previous=(q,w)
        clipped=np.clip(hand_q,limits[:,0]+1.e-6,limits[:,1]-1.e-6)
        # The FK helper expects a free joint. It is always placed outside the scene.
        env.batch.reset(mask,torch.tensor(clipped,dtype=torch.float32)[None],qd,w,twist,
                        torch.tensor([[3.,3.,3.,0.,0.,0.,1.]]),torch.zeros((1,6)))
        return env.batch.state()
    # ---------------- timeline
    bridge.reset(plant.home_arm)
    fq0 = env.perception.sent_finger(env.perception_state, torch.as_tensor(
        reference.q_ref[0], dtype=torch.float32)[None])[0].numpy().astype(float) if False else reference.q_ref[K]
    W_wrist0 = [W_ref @ matrix(reference.wrist_pose_ref[K][s]) for s in range(2)]
    home_R = [Rot.from_matrix(home_wrist[s][:3, :3]) for s in range(2)]
    filt_hz = params["arm.left_tracker_position_lowpass_hz"]
    ofilt_hz = params.get("arm.left_tracker_orientation_lowpass_hz", 0.)
    a_pos = TICK / (1 / (2 * np.pi * filt_hz) + TICK) if filt_hz > 0 else 1.
    a_rot = TICK / (1 / (2 * np.pi * ofilt_hz) + TICK) if ofilt_hz > 0 else 1.
    fp = fR = None
    t, rows, frames = 0., [], []
    def tick(target_p, target_R, finger_cmd):
        nonlocal fp, fR, t
        if fp is None:
            fp, fR = target_p.copy(), target_R.copy()
        else:
            fp = fp + a_pos * (target_p - fp)
            for s in range(2):
                fR[s] = Slerp([0, 1], Rot.from_matrix(np.stack([fR[s], target_R[s]])))(a_rot).as_matrix()
        ref_w = [inv(W_ref) @ tf(fp[s], fR[s]) for s in range(2)]
        cmd, diag, stopped = bridge.step(plant.arm_q(), tcp_targets(ref_w), TICK)
        plant.push(t, cmd, finger_cmd)
        plant.advance(t, TICK)
        t += TICK
        return diag, stopped

    # lead-in: Home -> reference frame 0 through the field chain, fingers to the frame-0 shape
    n_lead = int(round(args.lead_in / TICK))
    n_settle = int(round(args.settle / TICK))
    for k in range(n_lead + n_settle):
        u = rp.min_jerk(min(1., (k + 1) / n_lead))
        p = np.stack([(1 - u) * home_wrist[s][:3, 3] + u * W_wrist0[s][:3, 3] for s in range(2)])
        R = np.stack([Slerp([0, 1], Rot.concatenate([home_R[s], Rot.from_matrix(W_wrist0[s][:3, :3])]))(u).as_matrix()
                      for s in range(2)])
        fq = (1 - u) * plant.home_hand + u * fq0
        d.qpos[cube_qpos:cube_qpos + 7] = (0, 2, .5, 1, 0, 0, 0)
        d.qvel[cube_dof:cube_dof + 6] = 0
        _, stopped = tick(p, R, fq)
        if stopped:
            raise RuntimeError(f"Field controller stopped during the lead-in at {t:.2f} s")
        if k % 5 == 0:
            pass
    lead_err = [np.linalg.norm(plant.poses(plant.wrist_ids)[s][:3, 3] - W_wrist0[s][:3, 3]) * 1e3 for s in range(2)]

    # place the cube at the frame-0 reference pose (world) and hand over to the policy
    pose0 = np.asarray(reference.object_pose_ref[K], float).copy()
    pose0[:3] += np.asarray(args.cube_offset_mm) / 1000
    pose0[3:] = (Rot.from_rotvec(np.radians(args.cube_rotvec_deg)) * Rot.from_quat(pose0[3:])).as_quat()
    cube0 = W_ref @ matrix(pose0)
    d.qpos[cube_qpos:cube_qpos + 3] = cube0[:3, 3]
    d.qpos[cube_qpos + 3:cube_qpos + 7] = Rot.from_matrix(cube0[:3, :3]).as_quat(scalar_first=True)
    d.qvel[cube_dof:cube_dof + 6] = 0
    mujoco.mj_forward(m, d)


    print('lead wrist mm',lead_err,'W',W_ref[:3,3],flush=True)
    state=fk_state(plant.arm_q(),plant.hand_q())
    env._state=state
    env.progress=reset_progress(torch.zeros(1,dtype=torch.long))
    env.history=reset_history(state)
    env.perception_state=env.perception.reset(None,mask,torch.zeros(1,dtype=torch.long),state)
    pending_q=torch.as_tensor(np.asarray(plant.hand_q(),np.float32))[None]
    from dexgym.tasks.direct.bimanual_hoi_s0.perception import project_abd
    assert mdp.START_HOLD==10 and controls+mdp.START_HOLD==944
    camera=Camera(m,W_ref,args.seed,args.mode,944)
    print('camera ready',camera.driver,flush=True)
    gravity=env.batch.gravity()
    xlog=[];cmdlog=[];targets=[];diaglog=[];obs_duration=[];scores=[];actions=[]
    start=time.time()
    with torch.inference_mode():
        for step in range(args.steps):
            pos=next_goal_index(env.progress,env.num_states)
            goal=env._goal(pos,held(env.progress))
            x=features(state.finger_q,state.finger_qd,state.wrist_pose,state.wrist_twist,state.hand_points,
                       goal,env.history,gravity)
            if step in (0,1,100,500):
                from model import KEEP
                base=mdp.observation(state,goal,env.history,gravity,include_surface_geometry=False)
                torch.testing.assert_close(x,base[:,KEEP],rtol=0,atol=0)
                fake=replace(state,object_pose=torch.tensor([[-1.,2.,6.,0.,1.,0.,0.]]),
                         object_twist=torch.full_like(state.object_twist,100.))
                altered=mdp.observation(fake,goal,env.history,gravity,include_surface_geometry=False)
                assert torch.equal(x,altered[:,KEEP])
            cloud=camera.read(step,d)
            t0=time.perf_counter()
            action=net.step(x,goal.object_pose,cloud)
            obs_duration.append((time.perf_counter()-t0)*1000)
            xlog.append(x[0].numpy().copy());actions.append(action[0].numpy().copy())
            targets.append(goal.object_pose[0].numpy().copy())
            decoded = decode_action(action, goal, env.history, env.lower, env.upper, env.config.action,
                                    progress=env.progress)
            if bool(decoded.command_infeasible[0]):
                raise RuntimeError(f"Infeasible wrist command at control {step}")

            issued=decoded.issued.wrist_pose[0].numpy().astype(float)
            change=decoded.issued.finger_q-pending_q
            pending_q=project_abd(pending_q+(2./3.)*torch.where(change.abs()<.02,0.,change),(.31,.2))
            finger_cmd=pending_q[0].numpy()
            W_target = [W_ref @ matrix(issued[s]) for s in range(2)]
            p = np.stack([w[:3, 3] for w in W_target])
            R = np.stack([w[:3, :3] for w in W_target])

            cmdlog.append(np.r_[issued.flatten(),finger_cmd])
            for _ in range(5):
                diag,stopped=tick(p,R,finger_cmd)
                if stopped:raise RuntimeError(f'field controller stop at {step}')
                diaglog.append(diag.copy())
            env.history=commit_history(env.history,decoded)
            env.progress=replace(env.progress,cursor=pos,steps=env.progress.steps+1)
            state=fk_state(plant.arm_q(),plant.hand_q())
            if step%80==0:print('at',step,'wall',round(time.time()-start,1),'unique',len(camera.pc),flush=True)
    # Metric-only reader after ALL control commands have been computed.
    camera_meta=camera.save(d,args.out)
    np.savez_compressed(args.out/'commands.npz',x=xlog,goal=targets,action=actions,cmd=cmdlog,diag=diaglog,net_ms=obs_duration)
    qs=np.array(camera.history[1:]+[d.qpos.copy()])
    cube_q=qs[:,cube_qpos:cube_qpos+7]
    points=(cube_q[:,:3]-W_ref[:3,3])@W_ref[:3,:3]
    gt_R=Rot.from_matrix(W_ref[:3,:3]).inv()*Rot.from_quat(cube_q[:,[4,5,6,3]])
    target=np.stack(targets)
    pe=np.linalg.norm(points-target[:,:3],axis=1)*1e3
    re=np.rad2deg((gt_R.inv()*Rot.from_quat(target[:,3:])).magnitude())
    good=(pe<=10)&(re<=15)
    np.savez(args.out/'score.npz',pos=pe,rot=re,good=good)
    summary=dict(policy=SHA,profile=args.mode,seed=args.seed,steps=len(qs),mu=args.hand_friction,
        lead_mm=lead_err,good=int(good.sum()),final10=bool(good[-10:].all()),end_mm=float(pe[-1]),
        end_deg=float(re[-1]),net_ms=np.percentile(obs_duration,[50,95]).tolist(),camera=camera_meta,
        physics_dt=float(m.opt.timestep),offset_mm=args.offset_mm,
        first_pos30=next((i for i,v in enumerate(pe) if v>30),None),
        first_rot30=next((i for i,v in enumerate(re) if v>30),None))
    (args.out/'summary.json').write_text(json.dumps(summary,indent=2))
    print('done',summary,flush=True)
if __name__=='__main__':main()
