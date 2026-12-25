"""Short replays: does the simulated contact do to the block what the real contact did, from the same state with the same commands?

The arms follow the recorded joints, the fingers get the recorded commands through the exam's motor model (the two-arm exam's case keys), stiff springs hold the block on its recorded path.
Every GAP controls the springs let go (in a copy of the state) and the block is left to the fingers for AHEAD controls: what it then does differently from the record is the error of the contact model,
without the policy's reactions, so every stretch of every record is a test.  About 5 s per run and hand on one core.

flown(run) / simulated(folder): a record.   Hands(npz).case(i): exam hand i.   replay(record, case) -> dict: q (controls, 40) simulated encoder angles while held,
drift (releases, len(AT), 6) block against the record, mm in lab axes and deg in block axes, k the controls of release, f force of the springs (N, Nm)."""
from hand import *
from hand import _n
from scipy.signal import savgol_filter
from tracks import smooth
AHEAD, GAP, AT = 20, 10, (5, 10, 15, 20); SUB = 10; DEP = HERE.parent/"cube1_wristobs/deploy"
SPRINGS = (1500., 1.5)   # N/m, Nm/rad


def flown(run): x = robot(run); return dict(name=run, arm=x["arm"], q=x["q"], cmd=x["cmd"], M=smooth(x["M"]), n=x["n"])


def simulated(f, jit=(.35, .8), seed=0):
    """an exam run as the robot's sensors would have shown it"""
    f = Path(f); H = np.load(f/"hands.npz")["hands"]; A = np.load(f/"arms.npy"); T = np.load(f/"truth.npy"); n = len(T); k0 = np.linspace(0, len(A)-1, n+1).astype(int); M = np.tile(np.eye(4), (n, 1, 1)); M[:, :3, :3] = Rot.from_quat(T[:, 57:61]).as_matrix(); M[:, :3, 3] = T[:, 54:57]; M = M@equal(M[8])
    g = np.random.default_rng(seed); M[:, :3, 3] += g.normal(0, jit[0]/1000, (n, 3)); M[:, :3, :3] = M[:, :3, :3]@Rot.from_rotvec(np.radians(g.normal(0, jit[1], (n, 3)))).as_matrix()
    return dict(name=f.name, arm=A[k0[:-1], 14:28], q=np.r_[H[:1, 40:80], H[:-1, 40:80]], cmd=H[:, :40], M=smooth(M), n=n)   # q: before the control, like the robot's readings


class Hands:
    """exam hands as case keys: the formulas of two_cases.py"""
    def __init__(s, f=DATA/"c/msx_hands.npz"): s.h = dict(np.load(f)); s.M = json.loads((DEP/"measured_hand.json").read_text()); s.kv = np.array(json.loads("["+(DEP/"finger_kv.txt").read_text()+"]"))
    def __len__(s): return len(s.h["hard"])
    def case(s, i=None, **o):
        h = {k: (v.mean(0) if i is None else v[i]) for k, v in s.h.items()}; M = s.M; sl, re = np.array(M["spring_slope"], float), np.array(M["spring_rest_deg"], float); sl[[17, 37]], re[[17, 37]] = .06, 15.
        return dict(zero=np.array(M["zero_deg"])+h["zero"], strength=np.repeat(h["strength"], 4), hfric=np.maximum(M["friction_deg"], .6)*h["kfr"], hkv=s.kv, amps=1.5, skin=(.1+.8*h["hard"], 3-2*h["hard"]), glove=float(h["closer"]), spring=(sl, re), lag=.035, mu=h["mu"], arm_mm=h["offset"]+np.array([[.15, 1.4, 2.15], [-.15, -1.4, -2.15]]), soft=float(h.get("soft", .02)), tors=float(h.get("tors", 0.))) | o


def build(c):
    m = mj.MjModel.from_xml_path(str(LAB)); names = [_n(mj.mjtObj.mjOBJ_GEOM, g) for g in range(m.ngeom)]; hand = m.geom_priority == 1
    for g in CG:
        if m.geom_type[g] == 6: m.geom_size[g] = np.array([49.95, 49.95, 99.87])*5e-4
    for i, a in enumerate(ACT):
        m.actuator_gainprm[a, 0] *= c["strength"][i]; m.actuator_biasprm[a, 1] *= c["strength"][i]; m.actuator_biasprm[a, 2] *= c["hkv"][i]; kp = m.actuator_gainprm[a, 0]; x = kp*c["amps"]/(14 if i % 4 == 2 else 10); m.actuator_forcerange[a] = np.clip(m.actuator_forcerange[a], -x, x)
        j = m.actuator_trnid[a, 0]; m.dof_frictionloss[m.jnt_dofadr[j]] = np.radians(c["hfric"][i])*kp; m.jnt_stiffness[j] = c["spring"][0][i]*kp; m.qpos_spring[m.jnt_qposadr[j]] = np.radians(c["spring"][1][i])
    d0 = mj.MjData(m); mj.mj_kinematics(m, d0)
    for h, x in zip((0, 7), c["arm_mm"]): k = m.jnt_bodyid[J.index(ARM[h])]; m.body_pos[k] += d0.xmat[m.body_parentid[k]].reshape(3, 3).T@(1e-3*np.array(x))
    if c.get("turn") is not None:   # deg about the wrist's own axes: how the hand really sits on the arm
        for h, x in zip(("l_wrist", "r_wrist"), c["turn"]): k = m.body(h).id; q = Rot.from_quat(m.body_quat[k][[1, 2, 3, 0]])*Rot.from_rotvec(np.radians(x)); m.body_quat[k] = q.as_quat()[[3, 0, 1, 2]]
    if np.any(c.get("tors")): t = np.resize(c["tors"], 2) if np.ndim(c["tors"]) else np.array([c["tors"], 0.]); m.geom_condim[hand] = 6 if t[1] else 4; m.geom_friction[hand, 1:] = t   # m: turning on the spot, rolling
    for g in range(m.ngeom):
        n = names[g]
        if n[:2] in ("l_", "r_") and n.endswith("_col") and (m.geom_contype[g] or m.geom_conaffinity[g]): m.geom_margin[g] = c["glove"]/1000; m.geom_gap[g] = 0
        for i in range(10):
            if n.startswith(f"{'lr'[i//5]}_finger{i%5+1}_") and hand[g]: m.geom_friction[g, 0] = c["mu"][i]
        if hand[g] and "_finger" in n: m.geom_solimp[g, :3] = c["skin"][0], .95, c["skin"][1]/1000
    m.geom_solref[hand, 0] = c["soft"]
    if c.get("impratio"): m.opt.impratio = c["impratio"]
    if c.get("grams"): k = c["grams"]/1000/m.body_mass[CB]; m.body_mass[CB] *= k; m.body_inertia[CB] *= k
    for a in range(m.nu):   # the arms are led along their record
        if J[m.actuator_trnid[a, 0]] in ARM: m.actuator_gainprm[a] = 0; m.actuator_biasprm[a] = 0; m.actuator_forcerange[a] = 0
    m.dof_armature[DA] = 1e6   # and nothing moves them off it: neither weight nor the contacts
    return m


OWN = {g: i for i, G in enumerate(FG) for g in G}


def drag(m, d, c, mu0):
    """c["stick"] N per finger on top of friction x normal force: a finger that hardly touches still drags the block."""
    N_ = np.zeros(10); f = np.zeros(6)
    for i in range(d.ncon):
        x = d.contact[i]; a = x.geom2 if m.geom_bodyid[x.geom1] == CB else x.geom1 if m.geom_bodyid[x.geom2] == CB else -1; k = OWN.get(int(a))
        if k is not None: mj.mj_contactForce(m, d, i, f); N_[k] += f[0]
    for k, G in enumerate(FG): m.geom_friction[G, 0] = np.minimum(mu0[k]+np.resize(c["stick"], 10)[k]/max(N_[k], .1), c.get("cap", 1.))   # above 1 a finger can jam on an edge


DA = np.array([m.jnt_dofadr[J.index(x)] for x in ARM]); CV = m.jnt_dofadr[J.index("cube1_free")]


def replay(r, c, ahead=AHEAD, gap=GAP, at=AT, first=60, last=N-25):
    m = build(c); d = mj.MjData(m); n = r["n"]; z = np.radians(c["zero"]); M = np.stack([W4@x for x in r["M"]]); dt = m.opt.timestep
    ta = np.arange(n)*.02; fine = np.arange(n*SUB)*dt; A = np.stack([np.interp(fine, ta, r["arm"][:, i]) for i in range(14)], 1); V = np.gradient(A, dt, axis=0); V = savgol_filter(V, 21, 1, axis=0)
    P = interpolate(ta+.02, M, fine+dt); back = int(round(c["lag"]/dt)); cmd = np.repeat(r["cmd"]+z, SUB, 0); cmd = np.r_[np.repeat(cmd[:1], back, 0), cmd][:n*SUB]
    w = np.gradient(P[:, :3, 3], dt, axis=0); w = savgol_filter(w, 31, 1, axis=0); R = Rot.from_matrix(P[:, :3, :3]); om = np.zeros((len(P), 3)); om[:-1] = (R[1:]*R[:-1].inv()).as_rotvec()/dt; om = savgol_filter(om, 31, 1, axis=0); quat = R.as_quat()[:, [3, 0, 1, 2]]
    mass, (kx, kr) = m.body_mass[CB], SPRINGS; I = m.body_inertia[CB].mean(); cx, cr = 2*np.sqrt(kx*mass), 2*np.sqrt(kr*I)
    s0 = (first-15)*SUB; d.qpos[QA] = A[s0]; d.qpos[QH] = r["q"][first-15]+z; d.qpos[CQ:CQ+7] = np.r_[P[s0, :3, 3], quat[s0]]; mj.mj_forward(m, d); q = np.full((n, 40), np.nan); drift, ks, F, back_ = [], [], [], mj.MjData(m); spent = np.zeros(6)

    mu0 = [m.geom_friction[G, 0].copy() for G in FG]
    def go(s, held):
        if np.any(c.get("stick")) and s % 2 == 0: drag(m, d, c, mu0)
        d.qpos[QA] = A[s]; d.qvel[DA] = V[s]; d.ctrl[ACT] = cmd[s]
        if held:
            R = d.xmat[CB].reshape(3, 3); x = P[s]; f = kx*(x[:3, 3]-d.xpos[CB])+cx*(w[s]-d.qvel[CV:CV+3]); t = kr*Rot.from_matrix(x[:3, :3]@R.T).as_rotvec()+cr*(om[s]-R@d.qvel[CV+3:CV+6]); d.xfrc_applied[CB] = np.r_[f, t]; spent[:] += d.xfrc_applied[CB]/SUB
        else: d.xfrc_applied[CB] = 0
        mj.mj_step(m, d)
    for k in range(first-15, last):
        if k >= first and (k-first) % gap == 0 and k+ahead < n:
            mj.mj_copyData(back_, m, d); o = []; e0 = None
            for a in range(ahead):
                for s in range(k*SUB, (k+1)*SUB): go(s+a*SUB, False)
                if a+1 in at: X = P[(k+a+1)*SUB-1]; o.append(np.r_[1000*(d.qpos[CQ:CQ+3]-X[:3, 3]), (Rot.from_matrix(X[:3, :3]).inv()*Rot.from_quat(d.qpos[CQ+3:CQ+7][[1, 2, 3, 0]])).as_rotvec(degrees=True)])
            mj.mj_copyData(d, m, back_); drift.append(o); ks.append(k)
        spent[:] = 0
        for s in range(k*SUB, (k+1)*SUB): go(s, True)
        q[k] = d.qpos[QH]-z; F.append(spent.copy())
    return dict(q=q, drift=np.array(drift), k=np.array(ks), f=np.array(F), k0=first-15)


if __name__ == "__main__":
    import time
    H = Hands(); t = time.time(); r = flown("20261225T131022"); o = replay(r, H.case(0)); print("s", round(time.time()-t, 1)); np.set_printoptions(precision=1, suppress=True, linewidth=200)
    print("drift after 0.1/0.2/0.3/0.4 s, median abs mm and deg", np.median(np.linalg.norm(o["drift"][..., :3], axis=-1), 0), np.median(np.linalg.norm(o["drift"][..., 3:], axis=-1), 0)); print("springs N", np.median(np.linalg.norm(o["f"][:, :3], axis=1)), "Nm", np.median(np.linalg.norm(o["f"][:, 3:], axis=1)).round(4))
    dq = np.degrees(o["q"][60:680]-r["q"][61:681]); print("finger angles sim - record, median and spread deg\n", np.nanmedian(dq, 0).reshape(10, 4), "\n", np.nanstd(dq, 0).reshape(10, 4))
