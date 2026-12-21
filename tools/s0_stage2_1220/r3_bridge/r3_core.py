"""R3 policy and static kinematics only. No transport, driver or simulation steps.

One sample per 20 ms. Angles in radians, lengths in metres. Poses are xyz,xyzw
in the R3 reference frame, left first. A diagnostic result never authorizes motion.
"""
from dataclasses import replace
from hashlib import sha256
import importlib.util
import json
import os
import time
from pathlib import Path
import sys
from types import SimpleNamespace
import weakref

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
import torch
import yaml

from dexgym.tasks.direct.bimanual_hoi_s0 import mdp
from dexgym.tasks.direct.bimanual_hoi_s0.perception import project_abd
from dexgym.tasks.direct.bimanual_hoi_s0.physics import Layout
from dexgym.tasks.direct.bimanual_hoi_s0.physics.wrist_control import (
    CONTROL_DT, normalise_pose, twist_from_mujoco, twist_to_mujoco,
    wxyz_to_xyzw, xyzw_to_wxyz,
)
from dexgym.tasks.direct.bimanual_hoi_s0.sim_batch import hand_landmarks, landmark_indices
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import action_scales_for_saved_contract

TOOLS = Path.home() / "dexgym/tools"
WS = Path.home() / "teleop_ws"
LAB = TOOLS / "s0_stage2_1220/sim2sim_r3"
MODEL = TOOLS / "s0_sim2sim_lab_20261218/lab.xml"
LIB = TOOLS.parent / "worktrees/cube1-single-traj/artifacts/cube1_v3/sim2sim_08500_20261212/build/libteleop_core_bridge.so"
sys.path.insert(0, str(LAB))
from r3policy import Deploy, features


def _array(value, shape, dtype=float):
    a = np.asarray(value)
    if a.shape != shape or a.dtype.kind not in "iuf":
        raise ValueError(f"Expected numeric {shape}, got {a.shape}/{a.dtype}")
    a = np.ascontiguousarray(a, dtype=dtype)
    if not np.isfinite(a).all():
        raise ValueError(f"Non-finite value in {shape}")
    return a


def _transform(value):
    a = _array(value, (4, 4))
    r = a[:3, :3]
    if (np.max(abs(r.T @ r - np.eye(3))) > 1e-5 or np.linalg.det(r) <= 0
            or np.max(abs(a[3] - [0., 0., 0., 1.])) > 1e-8):
        raise ValueError("Expected a rigid homogeneous transform")
    return a


def _replay():
    src = WS / "tools/policy_action_replay/replay_policy_actions.py"
    spec = importlib.util.spec_from_file_location("replay_policy_actions", src)
    rp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rp)
    return rp


def _geometry(rp, wrist0):
    """Freeze lab_r3's home placement and TCP offsets. No plant instance."""
    if sha256(MODEL.read_bytes()).hexdigest() != "16e4c54b2ab4fbb5b135d013b8c1ab13dd452a8844461e7b0d2c87a74038ff25":
        raise ValueError("Unexpected lab geometry")
    cfg = yaml.safe_load((WS / "artifacts/cube1_response_v1/sim_cube1_hand22.yaml").read_text())
    cfg = cfg["whole_body_mujoco_driver"]["ros__parameters"]
    m = mj.MjModel.from_xml_path(str(MODEL))
    d = mj.MjData(m)
    arm, hand = [np.array([m.joint(n).qposadr[0] for n in names])
                 for names in (rp.ARM_JOINTS, rp.HAND_JOINTS)]
    if (arm.shape != (14,) or hand.shape != (40,) or len(set(np.r_[arm, hand])) != 54
            or any(m.joint(n).type[0] != mj.mjtJoint.mjJNT_HINGE for n in rp.ARM_JOINTS + rp.HAND_JOINTS)):
        raise ValueError("Unexpected arm/hand joint map")
    d.qpos[arm] = _array(cfg["home_positions_rad"], (14,))
    d.qpos[hand] = _array(cfg["hand_home_positions_rad"], (40,))
    mj.mj_kinematics(m, d)

    def body(name):
        b = d.body(name)
        return rp.tf(b.xpos, b.xmat.reshape(3, 3))

    def tcp(side):
        i = m.site("tcp_" + side).id
        p, r = np.empty(3), np.empty(9)
        mj.mj_local2Global(d, p, r, m.site_pos[i], m.site_quat[i], int(m.site_bodyid[i]), int(m.site_sameframe[i]))
        return rp.tf(p, r.reshape(3, 3))

    base = [body("Base_" + s) for s in "LR"]
    home = [body(s + "_wrist") for s in "lr"]
    mounts = [rp.inv(tcp(s)) @ h for s, h in zip("LR", home)]
    yaw = Rotation.from_euler("z", 180, degrees=True).as_matrix()
    mid = .5 * (home[0][:3, 3] + home[1][:3, 3])
    world_ref = rp.tf(mid - yaw @ wrist0[:, :3].mean(0) + np.array([0., .02, .20]), yaw)
    return arm, hand, base, mounts, world_ref


class Core:
    """Independent recurrent state per instance. Feed synchronized feedback and XYZRGB.

    profile=None reproduces Sim2Sim. A hand-eye calibration dict switches the
    two base frames together. Unaccepted profiles are for offline diagnosis only.
    """
    total = 944

    def __init__(self, profile=None):
        torch.set_num_threads(1)
        rp = self._rp = _replay()
        _, m, ref, _ = open_cube1_scene(Path(os.environ["LIBRARY"]), os.environ["CLIP"],
                                         None, Path(os.environ["Q"]))
        if (CONTROL_DT != .02 or mdp.START_HOLD != 10 or ref.control_intervals != 934
                or ref.num_states != 935):
            raise ValueError("R3 expects a 10-tick hold and 934 reference intervals")
        self.ref = ref
        self._model, self._data = m, mj.MjData(m)
        layout = self._layout = Layout(m)
        if [m.joint(int(i)).name for i in layout.joint_ids] != rp.HAND_JOINTS:
            raise ValueError("SDK and DexGym finger orders disagree")
        self.arm_names, self.hand_names = tuple(rp.ARM_JOINTS), tuple(rp.HAND_JOINTS)
        self._anchors, self._tips = landmark_indices(layout)
        self._limits = m.jnt_range[layout.joint_ids]
        self._lower, self._upper = [torch.tensor(x, dtype=torch.float32) for x in (layout.lower, layout.upper)]
        self._gravity = torch.tensor(m.opt.gravity, dtype=torch.float32)[None]
        # Fail closed on mismatched units or bridge profile, including for replay.
        for p,digest in [(LAB/'action.json','d9a3ac8053294d6aa54aed77ff0928908e17c8029764c14bb3b21177b254e1b0'),
                         (LAB/'field_1000/field_profile.txt','8c2a3f42da156a9e6ef65c64c9370ccd3ebc59ee8545662356b3b1dc5bf212c0'),
                         (TOOLS/'s0_fixed_1219/model.py','1e919f600890332d7f05d7907261e8f391ce2e05bf0e3ecf111c4bef43378160')]:
            if sha256(p.read_bytes()).hexdigest()!=digest:raise ValueError('R3 contract changed: '+p.name)
        self._action = action_scales_for_saved_contract(json.loads((LAB / "action.json").read_text()))
        self.arm_qpos, self.hand_qpos, bases, self._mounts, self.W_ref = _geometry(rp, ref.wrist_pose_ref[0])
        self.calibration_accepted = False
        if profile is None:
            left_ref = rp.inv(bases[0]) @ self.W_ref
            left_base = [np.eye(4), rp.inv(bases[0]) @ bases[1]]
            self._ref_base = [rp.inv(left_ref) @ b for b in left_base]
            self._base_ref = [rp.inv(b) @ left_ref for b in left_base]
        else:
            if type(profile["accepted"]) is not bool:
                raise ValueError("Invalid calibration status")
            self.calibration_accepted = profile["accepted"]
            ref_cam = _transform(profile["T_reference_camera"])
            if (np.max(abs(_transform(profile["T_simworld_reference"]) - self.W_ref)) > 1e-5
                    or np.max(abs(self.W_ref @ ref_cam - _transform(profile["T_simworld_camera"]))) > 1e-5):
                raise ValueError("Calibration does not match R3 reference frame")
            self._ref_base = [ref_cam @ rp.inv(_transform(profile[f"T_base_{s}_camera"]))
                              for s in ("left", "right")]
            self._base_ref = [rp.inv(b) for b in self._ref_base]
        path = LAB.parent / "cloud/L4_D_s1000/L4_R3.student.pt"
        self.backend = os.environ.get('R3_BACKEND', 'cpu')
        self.device = 'cpu'
        if self.backend == 'cpu':
            self._net = Deploy(path)
        elif self.backend in ('cuda_eager', 'cuda_graph'):
            from r3_cuda import CudaDeploy
            self._net = CudaDeploy(path, graph=self.backend != 'cuda_eager')
            self.device = torch.cuda.get_device_name()
        else:
            raise ValueError('Unknown R3 inference backend')
        bridge = self._bridge = rp.Bridge(LIB, LAB / "field_1000/field_profile.txt")
        self._destroy = weakref.finalize(self, bridge.lib.pr_destroy, bridge.h)
        self.reset()

    def reset(self):
        self._net.h = self._previous = self._history = self._pending = None
        self._progress = mdp.reset_progress(torch.zeros(1, dtype=torch.long))
        self._failed = False
        self._step = 0

    def wrists(self, arm):
        """Measured wrist poses (2,7) in the policy reference frame."""
        q = _array(arm, (14,)).reshape(2, 7)
        out = []
        for s in range(2):
            tcp = np.vstack([self._bridge.fk(s, q[s]), [0., 0., 0., 1.]])
            t = self._ref_base[s] @ tcp @ self._mounts[s]
            out.append(np.r_[t[:3, 3], Rotation.from_matrix(t[:3, :3]).as_quat()])
        return _array(out, (2, 7))

    def tcp_targets(self, wrist):
        """Convert two reference wrist poses to each arm's own base TCP (2,3,4)."""
        w = _array(wrist, (2, 7))
        if np.max(abs(np.linalg.norm(w[:, 3:], axis=1) - 1.)) > 1e-4:
            raise ValueError("Expected unit wrist quaternions")
        tcp = []
        for s in range(2):
            t = self._rp.tf(w[s, :3], Rotation.from_quat(w[s, 3:]).as_matrix())
            tcp.append((self._base_ref[s] @ t @ self._rp.inv(self._mounts[s]))[:3])
        return _array(tcp, (2, 3, 4))

    def check_ik(self, arm, wrist):
        """Static analytic reachability only. No rate, collision or safety verdict."""
        seed = _array(arm, (14,)).reshape(2, 7)
        tcp = self.tcp_targets(wrist)
        info = np.stack([self._bridge.ik_scan(s, tcp[s], seed[s], 2.5)[1] for s in range(2)])
        return dict(ok=(info[:, 3] > 0) & np.isfinite(info).all(1), info=info, tcp=tcp)

    def _hand_fk(self, q, w):
        # Preserve NativeBatch's fp32 feedback -> normalized fp64 free joints
        # -> fp32 landmarks. Only the wrists and 40 hinges contribute.
        last_q, last_w = self._previous if self._previous is not None else (q, w)
        qd = (q - last_q) / CONTROL_DT
        twist = mdp.trajectory_twist(last_w, w)
        pose = normalise_pose(w.numpy())
        local = twist_to_mujoco(pose, twist.numpy().astype(float))
        m, d, l = self._model, self._data, self._layout
        d.qpos[l.wrist_qpos] = xyzw_to_wxyz(pose[0])
        d.qpos[l.finger_qpos] = self._finger
        mj.mj_kinematics(m, d)
        pose = wxyz_to_xyzw(d.qpos[l.wrist_qpos])[None]
        ids = m.site_bodyid[self._tips]
        tips = d.xpos[ids] + np.einsum("...ij,...j->...i", d.xmat[ids].reshape(2, 5, 3, 3),
                                       m.site_pos[self._tips])
        def batch(a):
            return torch.tensor(a, dtype=torch.float32)[None]
        points = hand_landmarks(batch(d.xpos[l.wrist_ids]), batch(d.xanchor[self._anchors]), batch(tips))
        return SimpleNamespace(finger_q=batch(self._finger), finger_qd=qd, wrist_pose=batch(pose[0]),
                               wrist_twist=batch(twist_from_mujoco(pose, local)[0]), hand_points=points)

    @torch.inference_mode()
    def step(self, arm, hand, cloud):
        """Advance one tick. cmd = two target poses flattened, then 40 projected fingers."""
        if self._failed or self._step >= self.total:
            raise RuntimeError("R3 episode stopped, reset required")
        cloud = _array(cloud, (1024, 6), np.float32)
        if np.any((cloud[:, 3:] < 0.) | (cloud[:, 3:] > 1.)):
            raise ValueError("Expected RGB in [0,1]")
        hand = _array(hand, (40,))
        w = torch.tensor(self.wrists(arm), dtype=torch.float32)[None]
        q = torch.tensor(hand, dtype=torch.float32)[None]
        self._finger = np.clip(hand, self._limits[:, 0] + 1e-6, self._limits[:, 1] - 1e-6).astype("f")
        state = self._hand_fk(q, w)
        history = mdp.reset_history(state) if self._history is None else self._history
        pending = q if self._pending is None else self._pending
        pos = mdp.next_goal_index(self._progress, self.ref.num_states)
        def target(key):
            return torch.tensor(getattr(self.ref, key)[int(pos.item())], dtype=torch.float32)[None]
        goal = mdp.TrackingGoal(target("q_ref"), target("wrist_pose_ref"), target("object_pose_ref"),
                                torch.where(mdp.held(self._progress)[:, None], 0., target("object_twist_ref")),
                                target("hand_points_ref"))
        x = features(state.finger_q, state.finger_qd, state.wrist_pose, state.wrist_twist,
                     state.hand_points, goal, history, self._gravity)
        # A failure after recurrent inference must not leave a resumable half-step.
        self._failed = True
        t_net = time.perf_counter()
        action = self._net.step(x, goal.object_pose, cloud)
        self.net_ms = 1000 * (time.perf_counter() - t_net)
        decoded = mdp.decode_action(action, goal, history, self._lower, self._upper,
                                    self._action, progress=self._progress)
        if bool(decoded.command_infeasible[0]):
            raise RuntimeError(f"Infeasible wrist command at R3 tick {self._step + 1}")
        delta = decoded.issued.finger_q - pending
        pending = project_abd(pending + (2./3.) * torch.where(delta.abs() < .02, 0., delta), (.31, .2))
        cmd = np.r_[decoded.issued.wrist_pose[0].numpy().astype(float).ravel(), pending[0].numpy()]
        out = dict(x=x[0].numpy().copy(), goal=goal.object_pose[0].numpy().copy(),
                   action=action[0].numpy().copy(), cmd=_array(cmd, (54,)),
                   wrist=state.wrist_pose[0].numpy().copy(), step=self._step + 1)
        self._previous, self._pending = (q, w), pending
        self._history = mdp.commit_history(history, decoded)
        self._progress = replace(self._progress, cursor=pos, steps=self._progress.steps + 1)
        self._step += 1
        self._failed = False
        return out
