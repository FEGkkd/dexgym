"""Closed-loop deployment of a Cube1 actor on the teleop simulation (Marvin arms + Wuji hands).
# Copy of ~/dexgym/tools/s0_gt12_d435_1218/switch651.py (chris's F1 takeover harness) that accepts any actor.

The robot side is the teleop repository's offline field chain (tools/policy_action_replay): the
dual_arm_marvin_pedestal_100mm MuJoCo model with the whole_body_mujoco_driver delays, filters and
fitted gains, and the field TeleopCore (real_full + manimux_position_real_no_head profile, 8 Hz
tracker low-pass, IK, rate limits, safety gates) at 250 Hz. A 50x50x100 mm cube with the DexGym
mass and contact parameters is added to the model; only scoring and Teacher use object state. Students use simulated RGB-D.

Frames (the deployment chain agreed for the robot):
  wrist  : arm joints -> libKine FK -> TCP in its own base -> TCP-to-palm-root of the model
           (6 mm adapter included) -> left (primary) base via Lbase_from_Rbase
  object : simulator pose -> left base
  left base -> reference frame: one fixed placement (yaw 180 deg about +z, frame-0 wrist midpoint on
           the Home wrist midpoint, plus --offset)
The DexGym side is the task's own code: observation, action decoding, J1 projection and episode
bookkeeping run exactly as in evaluation; the measured state is written into a one-world DexGym
scene each control so hand landmarks and the camera-mode object history come from the same code.

usage: host.sh scripts/bimanual_hoi_s0/teleop_sim_deploy_cube1.py ACTOR OUT --teleop-ws ~/teleop_ws
       --bridge-lib .../libteleop_core_bridge.so [--hand-friction 0.22]
"""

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
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import load_v1g_actor
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import REWARD_CONFIG, action_scales_for_saved_contract
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_evaluate import _make_env

CONTROL_DT, TICK = .02, .004


def load_replay_tool(ws):
    path = ws / "tools/policy_action_replay/replay_policy_actions.py"
    spec = importlib.util.spec_from_file_location("replay_policy_actions", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def held_reference(reference, hold):
    """Frame 0 repeated `hold` extra controls at rest, then the original reference (as in the DexGym suite)."""
    from dataclasses import replace
    n, fields = reference.num_states, {}
    for name, value in vars(reference).items():
        if isinstance(value, np.ndarray) and value.ndim >= 1 and len(value) == n and name not in ("timestamps", "frame_ids"):
            head = np.repeat(value[:1], hold, axis=0)
            if name in ("qd_ref", "wrist_twist_ref", "object_twist_ref", "command_rate"):
                head = np.zeros_like(head)
            fields[name] = np.concatenate((head, value), axis=0)
    dt = float(reference.timestamps[1] - reference.timestamps[0])
    fields["timestamps"] = np.arange(n + hold, dtype=reference.timestamps.dtype) * dt
    fields["frame_ids"] = np.arange(n + hold, dtype=reference.frame_ids.dtype)
    return replace(reference, **fields)


def plant_with_cube(rp, model_path, sim_cfg, response, hand_friction, ghost=False, extra_delay=0.):
    ghost = False  # video here renders without the reference ghost: the model must match the recorded prefix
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("actor", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--teleop-ws", type=Path, default=Path.home() / "teleop_ws")
    ap.add_argument("--bridge-lib", type=Path, required=True)
    ap.add_argument("--library", type=Path,
                    default=Path("/home/ubuntu/hoi_ws/hoi_mocap/outputs/reference_trajectory_library_v3abd_20261211"))
    ap.add_argument("--clip", default="3456ebf3/002030_002401")
    ap.add_argument("--qualification", type=Path,
                    default=Path("artifacts/cube1_v3/inputs_v3abd_002030_002401_x1.5/rsi_qualification.json"))
    ap.add_argument("--offset", type=float, nargs=3, default=[0., .10, .20])
    ap.add_argument("--lbase-from-rbase", type=Path, help="JSON 4x4; default: the simulator's own bases")
    ap.add_argument("--hand-friction", type=float, default=.22,
                    help="teleop hand geom friction (model 0.7; default: the measured real palm-cube friction 0.22)")
    ap.add_argument("--lead-in", type=float, default=4.)
    ap.add_argument("--settle", type=float, default=1.5)
    ap.add_argument("--after-failure", type=float, default=1., help="seconds recorded after a failure")
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--model", type=Path,
                    default=Path.home() / "teleop_ws/artifacts/cube1_response_v1/dual_arm_marvin_hand22_response.xml",
                    help="dual-arm MJCF; default: the Hand 2.2 model with the nov12 finger gains (same hand as training)")
    ap.add_argument("--hand-response", choices=("direct", "r17"), default="r17",
                    help="r17: apply the trained finger driver response (10 ms first order, 0.02 rad deadband) in sim")
    ap.add_argument("--cube-offset-mm", type=float, nargs=3, default=[0., 0., 0.],
                    help="initial cube position offset in the reference frame")
    ap.add_argument("--cube-rotvec-deg", type=float, nargs=3, default=[0., 0., 0.],
                    help="initial cube rotation, left-multiplied in the reference frame")
    ap.add_argument("--cube-mass-scale", type=float, default=1., help="cube mass and inertia factor")
    ap.add_argument("--hold", type=int, default=0, help="repeat reference frame 0 at rest for this many controls")
    ap.add_argument("--freeze", default="[]",
                    help='JSON list of {"step", "controls"}: the robot keeps executing the last command for that many '
                         "controls while the policy and the reference move on (a student lagging behind)")
    ap.add_argument("--push", default="[]",
                    help='JSON list of {"step", "controls", "offset_mm", "rotvec_deg"} (reference frame): both wrist '
                         "commands move rigidly about the goal cube for that many controls (a student off the reference)")
    ap.add_argument("--kicks", default="[]",
                    help='JSON list of {"step", "linear_m_s" (reference frame), "angular_rad_s" (cube frame)} added '
                         "to the cube velocity after that control")
    # deployment errors (boundary search); the scorer always uses the true cube pose
    ap.add_argument("--finger-kp-scale", type=float, default=1., help="hand actuator stiffness factor")
    ap.add_argument("--finger-kd-scale", type=float, default=1., help="hand actuator damping factor")
    ap.add_argument("--finger-delay", type=int, default=0, help="finger commands arrive this many controls late")
    ap.add_argument("--arm-delay", type=float, default=0., help="extra arm command delay, seconds")
    ap.add_argument("--rbase-error-mm", type=float, nargs=3, default=[0., 0., 0.],
                    help="error of the believed left-to-right base calibration (translation, right base frame)")
    ap.add_argument("--rbase-error-deg", type=float, nargs=3, default=[0., 0., 0.], help="rotation vector of that error")
    ap.add_argument("--object-bias-mm", type=float, nargs=3, default=[0., 0., 0.],
                    help="constant bias of the observed cube position (reference frame)")
    ap.add_argument("--object-bias-deg", type=float, nargs=3, default=[0., 0., 0.],
                    help="constant bias of the observed cube orientation (rotation vector, reference frame)")
    ap.add_argument("--object-delay", type=int, default=0, help="observed cube pose and twist are this many controls old")
    ap.add_argument("--perception-scale", type=float, default=float(os.environ.get("EVAL_PERCEPTION_SCALE", 0.)),
                    help="training perception model on the policy's observation (0 exact, 1 full noise and latency)")
    ap.add_argument("--pregrasp", type=int, default=0,
                    help="controls the policy runs on the start frame with the cube pinned (a hand-over), before release")
    ap.add_argument("--passive-hold", action="store_true",
                    help="ignore the policy and hold the start frame's wrists and fingers (static grasp check)")
    ap.add_argument("--start-frame", type=int, default=0,
                    help="hand over at this reference frame: lead-in to its wrists and finger shape, cube placed at rest")
    ap.add_argument("--compensation", choices=("full", "arm"), default="full",
                    help="gravity compensation on arm+hand (training hand has it) or arm only")
    args = ap.parse_args()
    args.qualification=Path(os.environ["Q"])
    args.library=Path(os.environ["LIBRARY"])
    args.clip=os.environ["CLIP"]
    assert args.pregrasp==args.start_frame==args.hold==0
    sys.path.insert(0,os.environ['GT12ROOT'])
    from lab_controller import Roll

    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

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
    if args.hold:
        reference, starts = held_reference(reference, args.hold), np.asarray([0], dtype=np.int64)
    m.body_mass[cube_body] *= args.cube_mass_scale
    m.body_inertia[cube_body] *= args.cube_mass_scale
    kicks = {int(k["step"]): k for k in json.loads(args.kicks)}
    freezes, pushes = json.loads(args.freeze), json.loads(args.push)
    last_command = None
    actor, metadata = load_v1g_actor(args.actor)
    actor = actor.cpu().eval()
    action_config = action_scales_for_saved_contract(metadata["physical_identity"]["action"])
    controls = reference.control_intervals
    K = args.start_frame
    if K and args.hold:
        raise ValueError("--start-frame and --hold are exclusive")
    env = _make_env(model, reference, starts, "cpu", controls, reward_config=REWARD_CONFIG,
                    action_config=action_config)
    env.perception = Perception()
    # Sensing: exact by default; --perception-scale 1 adds the training camera/proprioception noise and object latency.
    # The real arm chain replaces the arm model either way.
    env.perception.scale, env.perception.arm_scale = args.perception_scale, 0.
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

    R_ref_world = (ref_Lbase @ inv(W_Lbase))[:3, :3]

    def measured_state():
        mujoco.mj_forward(m, d)
        q_arm = plant.arm_q()
        wr = wrists_in_ref(q_arm)
        twist = np.zeros((2, 6))
        vel = np.zeros(6)
        for s, body in enumerate(plant.wrist_ids):
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, body, vel, 0)
            twist[s] = np.concatenate([R_ref_world @ vel[3:], R_ref_world @ vel[:3]])
        cube_world = tf(d.xpos[cube_body].copy(), d.xmat[cube_body].reshape(3, 3).copy())
        cube_ref = ref_Lbase @ inv(W_Lbase) @ cube_world
        mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_XBODY, cube_body, vel, 0)
        cube_twist = np.concatenate([R_ref_world @ vel[3:], R_ref_world @ vel[:3]])
        return dict(finger_q=plant.hand_q(), finger_qd=d.qvel[hand_dof].copy(),
                    wrist=np.stack([pose7(w) for w in wr]), wrist_twist=twist,
                    obj=pose7(cube_ref), obj_twist=cube_twist)

    object_bias = Rot.from_rotvec(np.radians(args.object_bias_deg))
    measurements = []

    def observed(meas):
        """What the policy sees: the cube pose biased and delayed; the hands as measured."""
        measurements.append(meas)
        late = measurements[max(0, len(measurements) - 1 - args.object_delay)]
        pose = np.asarray(late["obj"], float).copy()
        pose[:3] += np.asarray(args.object_bias_mm) / 1000
        pose[3:] = (object_bias * Rot.from_quat(pose[3:])).as_quat()
        return dict(meas, obj=pose, obj_twist=late["obj_twist"])

    limits = env.model.jnt_range[np.asarray(env.batch.layout.joint_ids)]
    clamps = []

    def write_dexgym(meas):
        t = lambda x: torch.as_tensor(np.asarray(x, np.float32))[None]
        mask = torch.ones(1, dtype=torch.bool)
        # The teleop hand model's joint range can exceed the DexGym one by a little; the scene accepts only its own.
        q = np.asarray(meas["finger_q"], np.float64)
        clipped = np.clip(q, limits[:, 0] + 1e-6, limits[:, 1] - 1e-6)
        clamps.append(float(np.abs(clipped - q).max()))
        env.batch.reset(mask, t(clipped), t(meas["finger_qd"]), t(meas["wrist"]), t(meas["wrist_twist"]),
                        t(meas["obj"]), t(meas["obj_twist"]))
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
    renderer = None
    if args.video:
        renderer = mujoco.Renderer(m, 480, 640)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = W_ref[:3, 3] + Ryaw @ np.array([0, 0, .05])
        cam.distance, cam.azimuth, cam.elevation = .75, 90., -25.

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

    def show_target(pose_ref):
        if renderer is not None and m.nmocap > 0:
            T = W_ref @ matrix(np.asarray(pose_ref, float))
            d.mocap_pos[0] = T[:3, 3]
            d.mocap_quat[0] = np.roll(Rot.from_matrix(T[:3, :3]).as_quat(), 1)

    show_target(reference.object_pose_ref[K])

    def snapshot(label):
        if renderer is not None:
            renderer.update_scene(d, cam)
            frames.append(renderer.render().copy())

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
            snapshot("lead-in")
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

    hand_geom = np.array([m.body(int(b)).name.startswith(("l_", "r_")) for b in m.geom_bodyid])
    cube_geom = m.geom("cube1_collision").id
    c = d.contact
    touching = ((c.geom1 == cube_geom) & hand_geom[c.geom2]) | ((c.geom2 == cube_geom) & hand_geom[c.geom1])
    initial_penetration_mm = float(-1000 * np.min(c.dist[touching], initial=0.))

    mask = torch.ones(1, dtype=torch.bool)
    state = write_dexgym(observed(measured_state()))
    env._state = state
    env.progress = reset_progress(torch.full((1,), K, dtype=torch.long))
    env.history = reset_history(state)
    env.perception_state = env.perception.reset(None, mask, torch.zeros(1, dtype=torch.long), state)
    obs = env._observation()
    run=Roll(args.out,m,d,W_ref,env)
    assert run.mode=='teacher' and args.pregrasp==0
    tag=os.environ['PREFIX651']
    folder=Path(os.environ['GT12ROOT'])/'lab'/tag
    tape=dict(np.load(folder/'lab.npz'))
    original=json.loads((folder/'summary.json').read_text())
    assert original['model_sha256']==hashlib.sha256(args.model.read_bytes()).hexdigest()
    assert original['hand_friction']==args.hand_friction==.22
    pass  # any actor (the original pins gt12@37000)
    cuts=[0] if tag=='gt12_teacher_0' else list(map(int,os.environ.get('CUTS','650,651,640,630,610,660').split(',')))
    cuts=sorted(cuts)
    cut=None
    assert len(tape['action'])>cuts[-1]
    base_out=args.out
    pending_q = torch.as_tensor(np.asarray(plant.hand_q(), np.float32))[None]
    from dexgym.tasks.direct.bimanual_hoi_s0.perception import project_abd
    failure_at, stop_at, diag_rows = None, None, []
    finger_queue = [np.asarray(plant.hand_q())] * args.finger_delay
    with torch.inference_mode():
        from dexgym.tasks.direct.bimanual_hoi_s0.mdp import START_HOLD

        for step in range(-args.pregrasp, controls + START_HOLD):  # a start hold spends controls before the cursor moves
            pinned = step < 0
            if cut is None and step in cuts:
                np.testing.assert_array_equal(np.array(run.q),tape['q'][:step+1])
                np.testing.assert_array_equal(d.qpos,tape['q'][step])
                # A process copy keeps all physics, filter, history and native IK states.
                pid=0 if step==cuts[-1] else os.fork()
                if pid:
                    assert os.waitpid(pid,0)[1]==0
                else:
                    cut=step
                    args.out=run.out=base_out/str(cut)
                    args.out.mkdir(exist_ok=True)
                    run.info.update(controller='gt12_takeover',prefix=tag,prefix_steps=cut,first_gt_action=cut+1,prefix_q_exact=True)
            action = actor.simulation_action(obs) if cut is not None else torch.from_numpy(tape['action'][step][None].copy())
            run.actions.append(action[0].detach().numpy().copy())
            goal = env._goal(next_goal_index(env.progress, env.num_states), held(env.progress))
            decoded = decode_action(action, goal, env.history, env.lower, env.upper, env.config.action,
                                    progress=env.progress)
            if bool(decoded.command_infeasible[0]):
                raise RuntimeError(f"Infeasible wrist command at control {step}")
            finger_cmd = env.perception.sent_finger(env.perception_state, decoded.issued.finger_q)[0].numpy()
            issued = decoded.issued.wrist_pose[0].numpy().astype(float)
            if args.hand_response == "r17":  # the driver response the training hand had, applied once, in sim
                change = decoded.issued.finger_q - pending_q
                pending_q = project_abd(pending_q + (2. / 3.) * torch.where(change.abs() < .02, 0., change), (.31, .2))
                finger_cmd = pending_q[0].numpy()
            frozen = any(f["step"] <= step < f["step"] + f["controls"] for f in freezes)
            if frozen and last_command is not None:
                issued, finger_cmd = last_command
            for push in pushes:
                if push["step"] <= step < push["step"] + push["controls"]:
                    turn = Rot.from_rotvec(np.radians(push.get("rotvec_deg", (0., 0., 0.))))
                    centre = goal.object_pose[0, :3].numpy().astype(float)
                    issued = issued.copy()
                    for side in range(2):
                        issued[side, :3] = (centre + turn.apply(issued[side, :3] - centre)
                                            + np.asarray(push.get("offset_mm", (0., 0., 0.))) / 1000)
                        issued[side, 3:] = (turn * Rot.from_quat(issued[side, 3:])).as_quat()
            last_command = (issued, finger_cmd)
            if args.passive_hold:  # no policy: hold the start frame's wrists and finger shape (grasp stability check)
                issued, finger_cmd = np.asarray(reference.wrist_pose_ref[K], float), np.asarray(reference.q_ref[K], float)
            W_target = [W_ref @ matrix(issued[s]) for s in range(2)]
            p = np.stack([w[:3, 3] for w in W_target])
            R = np.stack([w[:3, :3] for w in W_target])
            finger_queue.append(np.asarray(finger_cmd))
            finger_cmd = finger_queue[max(0, len(finger_queue) - 1 - args.finger_delay)]
            for _ in range(int(round(CONTROL_DT / TICK))):
                diag, stopped = tick(p, R, finger_cmd)
                if pinned:  # the cube is held at its start pose while the hand closes on it
                    d.qpos[cube_qpos:cube_qpos + 3] = cube0[:3, 3]
                    d.qpos[cube_qpos + 3:cube_qpos + 7] = Rot.from_matrix(cube0[:3, :3]).as_quat(scalar_first=True)
                    d.qvel[cube_dof:cube_dof + 6] = 0
                    mujoco.mj_forward(m, d)
                diag_rows.append(diag.copy())
                if stopped and stop_at is None:
                    stop_at = step
            show_target(goal.object_pose[0].numpy())
            snapshot("policy")
            meas = measured_state()
            state = write_dexgym(meas)
            env._state = state
            cube_down = goal.object_pose[:, 2] - state.object_pose[:, 2]
            distance = torch.linalg.vector_norm(state.object_pose[:, None, :3] - state.wrist_pose[..., :3], dim=-1)
            dropped = (cube_down > env.config.drop_distance_m) & (distance > env.config.wrist_release_radius_m).all(-1)
            transition = advance(env.progress, state, goal, None, controls, dropped=dropped, raw_action=action,
                                 num_states=env.num_states, config=env.config.termination)
            p_err, r_err, _, _ = object_errors(state, goal)
            env.progress = reset_progress(torch.full((1,), K, dtype=torch.long)) if pinned else transition.progress
            env.history = commit_history(env.history, decoded)
            state = write_dexgym(observed(meas))  # scoring above used the truth; the policy sees this
            env._state = state
            env.perception_state = env.perception.advance(env.perception_state, state, env.progress.steps,
                                                          decoded.issued.finger_q)
            obs = env._observation()
            if pinned:
                continue
            frame = int(env.progress.cursor[0])
            ref_w = reference.wrist_pose_ref[frame]
            run.log(d,frame,p_err,r_err)
            rows.append(dict(
                frame=frame, object_position_mm=float(p_err[0]) * 1e3, object_rotation_deg=float(r_err[0]) * 180 / np.pi,
                wrist_cmd=issued, wrist=meas["wrist"], wrist_ref=ref_w, finger_cmd=finger_cmd, finger_q=meas["finger_q"],
                obj=meas["obj"], dropped=bool(dropped[0])))
            if bool(transition.failure[0]) and failure_at is None:
                failure_at = frame
            if failure_at is not None and frame >= failure_at:
                break
            if bool(transition.reference_end[0]):
                break
            kick = kicks.get(step + 1)
            if kick is not None:  # a slip: cube velocity change after this control, seen by the next observation
                d.qvel[cube_dof:cube_dof + 3] += W_ref[:3, :3] @ np.asarray(kick["linear_m_s"])
                d.qvel[cube_dof + 3:cube_dof + 6] += np.asarray(kick["angular_rad_s"])
                measurements.pop()
                env._state = write_dexgym(observed(measured_state()))
                obs = env._observation()

    assert cut is not None
    if tag=='gt12_teacher_0':
        np.testing.assert_array_equal(np.array(run.q),tape['q'])
        np.testing.assert_array_equal(np.array(run.actions),tape['action'])
    run.save()
    # ---------------- metrics
    st = lambda k: np.stack([r[k] for r in rows])
    upto = len(rows) if failure_at is None else next(i for i, r in enumerate(rows) if r["frame"] >= failure_at) + 1
    wrist, wrist_cmd, wrist_ref = st("wrist")[:upto], st("wrist_cmd")[:upto], st("wrist_ref")[:upto]

    def wrist_err(a, b):
        pos = np.linalg.norm(a[..., :3] - b[..., :3], axis=-1) * 1e3
        rot = np.degrees((Rot.from_quat(a[..., 3:].reshape(-1, 4)).inv() * Rot.from_quat(b[..., 3:].reshape(-1, 4)))
                         .magnitude()).reshape(pos.shape)
        return pos, rot

    pct = lambda x: dict(p50=round(float(np.percentile(x, 50)), 2), p95=round(float(np.percentile(x, 95)), 2),
                         max=round(float(np.max(x)), 2))
    cmd_pos, cmd_rot = wrist_err(wrist, wrist_cmd)
    ref_pos, ref_rot = wrist_err(wrist, wrist_ref)
    obj_rot = np.array([r["object_rotation_deg"] for r in rows[:upto]])
    obj_pos = np.array([r["object_position_mm"] for r in rows[:upto]])
    diag = np.stack(diag_rows)
    fields = rp.DIAG
    summary = dict(
        cube_com_local_m=m.body_ipos[cube_body].tolist(),
        actor=str(args.actor), complete=failure_at is None and rows[-1]["frame"] == reference.num_states - 1,
        failure_frame=failure_at, last_frame=rows[-1]["frame"], frames=reference.num_states,
        hand_friction=args.hand_friction, model=str(args.model),
        model_sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(), hand_response=args.hand_response,
        compensation=args.compensation, cube_offset_mm=args.cube_offset_mm, cube_rotvec_deg=args.cube_rotvec_deg,
        cube_mass_scale=args.cube_mass_scale, hold=args.hold, kicks=list(kicks.values()), freeze=freezes, push=pushes,
        initial_penetration_mm=round(initial_penetration_mm, 3), start_frame=K,
        deployment_errors=dict(finger_kp_scale=args.finger_kp_scale, finger_kd_scale=args.finger_kd_scale,
                               finger_delay=args.finger_delay, arm_delay=args.arm_delay,
                               rbase_error_mm=args.rbase_error_mm, rbase_error_deg=args.rbase_error_deg,
                               object_bias_mm=args.object_bias_mm, object_bias_deg=args.object_bias_deg,
                               object_delay=args.object_delay),
        placement=dict(yaw_deg=180, world_from_reference_translation_m=W_ref[:3, 3].round(4).tolist(),
                       lbase_from_reference=Lbase_ref.round(5).tolist(),
                       lbase_from_rbase=Lbase_from_Rbase.round(5).tolist(),
                       tcp_to_palm_root_m=[tcp_to_wrist[s][:3, 3].round(5).tolist() for s in range(2)]),
        lead_in_end_wrist_error_mm=[round(x, 2) for x in lead_err],
        object_rotation_error_deg=pct(obj_rot), object_position_error_mm=pct(obj_pos),
        first_frame_rotation_over_30deg=next((r["frame"] for r in rows if r["object_rotation_deg"] > 30), None),
        wrist_actual_vs_command_mm=pct(cmd_pos), wrist_actual_vs_command_deg=pct(cmd_rot),
        wrist_actual_vs_reference_mm=pct(ref_pos), wrist_actual_vs_reference_deg=pct(ref_rot),
        finger_actual_vs_command_rad=pct(np.abs(st("finger_q")[:upto] - st("finger_cmd")[:upto]).max(1)),
        field_controller=dict(stop_at_control=stop_at,
                              rate_limited_fraction=diag[:, :, fields.index("rate_limited")].mean(0).round(3).tolist(),
                              accepted_fraction=diag[:, :, fields.index("accepted")].mean(0).round(3).tolist()),
    )
    summary.update(run.info)
    summary.update(start_hold=int(START_HOLD),controls_done=len(rows),n_goal=934,steps_expected=controls+START_HOLD,
                   good=int(((obj_rot<=15)&(obj_pos<=10)).sum()),p_rms=float(np.mean(obj_pos**2)**.5),
                   r_rms=float(np.mean(obj_rot**2)**.5))
    assert len(rows)==len(run.actions)
    if summary['complete']:assert len(rows)==944

    summary['decoder_contract']=summary.pop('actor')
    summary['dropped']=bool(rows[-1]["dropped"])
    summary["finger_clamp_rad"] = dict(steps=int(sum(c > 0 for c in clamps)), max=max(clamps, default=0.))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(args.out / "trace.npz", **{k: st(k) for k in ("frame", "object_position_mm",
                        "object_rotation_deg", "wrist_cmd", "wrist", "wrist_ref", "finger_cmd", "finger_q", "obj")})
    if frames:
        import subprocess  # system ffmpeg; imageio here has no video backend

        h, w = frames[0].shape[:2]
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                        "-r", "50", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
                        str(args.out / "teleop_sim.mp4")], input=np.stack(frames).tobytes(), check=True)
    print('RESULT',tag,cut,len(rows),summary['complete'],round(obj_pos[-1],3),round(obj_rot[-1],3),flush=True)


if __name__ == "__main__":
    main()
