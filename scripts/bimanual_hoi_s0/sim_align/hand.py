"""Finger and block geometry of the two-arm lab model: where a finger touches, how deep, and which force the finger's joints say it carries."""
from common import *
import mujoco as mj
LAB = DATA/"lab/home/dexgym/tools/s0_sim2sim_lab_20261218/lab.xml"; m = mj.MjModel.from_xml_path(str(LAB)); d = mj.MjData(m)
_n = lambda t, i: mj.mj_id2name(m, t, i) or ""; J = [_n(mj.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt)]
ARM = [f"Joint{k+1}_{s}" for s in "LR" for k in range(7)]; HAND = [x for x in J if x.startswith("l_")]+[x for x in J if x.startswith("r_")]
QA, QH = (np.array([m.jnt_qposadr[J.index(x)] for x in L]) for L in (ARM, HAND)); DH = np.array([m.jnt_dofadr[J.index(x)] for x in HAND]); CQ = m.jnt_qposadr[J.index("cube1_free")]; CB = m.jnt_bodyid[J.index("cube1_free")]
CG = [g for g in range(m.ngeom) if m.geom_bodyid[g] == CB and (m.geom_contype[g] or m.geom_conaffinity[g])]
FG = [[g for g in range(m.ngeom) if _n(mj.mjtObj.mjOBJ_GEOM, g).startswith(f"{s}_finger{k}_") and m.geom_contype[g]] for s in "lr" for k in range(1, 6)]
for g in CG: m.geom_size[g] = np.array([49.95, 49.95, 99.87])*5e-4 if m.geom_type[g] == 6 else m.geom_size[g]
KP = np.zeros(40); ACT = np.zeros(40, int)
for a in range(m.nu):
    j = m.actuator_trnid[a, 0]
    if J[j] in HAND: KP[HAND.index(J[j])] = m.actuator_gainprm[a, 0]; ACT[HAND.index(J[j])] = a
W4 = bundle.d["world_from_reference"].astype(float); cor = json.loads((DATA/"runs/pose_input.json").read_text())["correction"]; ZERO = np.radians(cor["zero_deg"]); OFF = np.array(cor["hands_mm"])


def look(arm, fing, M, off=OFF, tau=None, far=.03):
    """arm 14, true finger angles 40, block pose in the reference frame, off mm per hand (lab axes), tau 40 joint torques of the drives.
    -> per finger: gap mm, contact point and outward block normal in block axes, contact point in the axes of the finger geom, geom, force on the block (block axes, N; least squares from the joint torques), its misfit."""
    d.qpos[QA] = arm; d.qpos[QH] = fing; X = W4@M; d.qpos[CQ:CQ+3] = X[:3, 3]; z = np.zeros(4); mj.mju_mat2Quat(z, X[:3, :3].ravel()); d.qpos[CQ+3:CQ+7] = z; mj.mj_kinematics(m, d); mj.mj_comPos(m, d); R = X[:3, :3]; out = np.full((10, 15), np.nan); jac = np.zeros((3, m.nv))
    for i, G in enumerate(FG):
        o = np.asarray(off[i//5])/1000; best = far; v = None
        for g in G:
            keep = d.geom_xpos[g].copy(); d.geom_xpos[g] = keep+o
            for h in CG:
                ft = np.zeros(6); x = mj.mj_geomDistance(m, d, g, h, far, ft)
                if x < best: best = x; v = (g, ft.copy())
            d.geom_xpos[g] = keep
        out[i, 0] = best*1000
        if v is None: continue
        g, ft = v; pb = R.T@(ft[3:]-X[:3, 3]); H = m.geom_size[CG[0]]; a = int(np.argmax(np.abs(pb)-H)); nb = np.zeros(3); nb[a] = np.sign(pb[a])
        out[i, 1:4] = pb*1000; out[i, 4:7] = nb; out[i, 7:10] = d.geom_xmat[g].reshape(3, 3).T@(ft[:3]-d.geom_xpos[g]-o)*1000; out[i, 10] = g
        if tau is not None:
            mj.mj_jac(m, d, jac, None, ft[:3]-o, m.geom_bodyid[g]); A = (jac[:, DH[4*i:4*i+4]].T)@R; f, *_ = np.linalg.lstsq(np.vstack([A, 1e-4*np.eye(3)]), np.r_[tau[4*i:4*i+4], np.zeros(3)], rcond=None); out[i, 11:14] = f; out[i, 14] = np.linalg.norm(A@f-tau[4*i:4*i+4])
    return out
