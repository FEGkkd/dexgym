"""The robot-side code (pose_core, NumPy) flying the sim2sim lab: only joint feedback and delayed camera poses go in, as on the robot.
At every control the training code gets the same inputs and must give the same 1199 columns, action and command.
ahead [position, rotation]: controls of feed-forward along the reference. bundle: another bundle than BUNDLE.npz for this case.
usage (training machine, TRAJ=new1, through ../sim2sim/run.sh): check_sim.py ACTOR.pt BUNDLE.npz OUT_DIR WORKERS 'JSON list of cases'
case: name, mm, deg, seed (placement); age_ms [lo, hi] picture-to-arrival, hz pictures per second, noise 0/1 (measured tracker errors), loss (chance per second),
flip (start orientation, 0-7, plus one localizer flip during the run), force, torque, hit (three pushes), cal_mm/cal_deg (hand-eye error), jitter_ms,
wrong [at, miss, last]: at that second no poses for miss s, then for last s a wrong find 310 mm off, then right again; far (limit of the wrong-find gate, m),
vel (arm.analytic_sdk_velocity_ratio, the controller's joint speed cap, 35 on the robot), slow (extra delay of the arms, s: one number for joints 5-7 of both arms, or 14 numbers; FIT below matches the robot run of 2026-12-23),
mu (hand friction, default 0.4: chris 2026-12-24, measured 0.317, 0.487 and 0.537 with the gloves on; the hand's value alone counts at a contact, see mu_contact in the results); spin 1 (picture errors about the long axis as on the robot); start [mm, mm, mm, deg, deg, deg]: block offset in its own axes at the start instead of mm/deg; hbias (1 = the standing finger error of the robot,
hbias.json), hlag (extra finger delay, s), hkp (finger stiffness factor), size [x, y, z] (block edges in mm; default the real block, 49.95 x 49.95 x 99.87: chris read 48.35 x 48.35 x 98.27 on 2026-12-23 with a tool that reads 1.6 mm short; the policy's reference has 50 x 50 x 100), tors (torsional friction of the finger pads in m, or [torsional, rolling]), soft (contact time constant of the pads, s), by_name (friction of some hand geoms), glove (thicker fingers), replay (.npy of recorded commands, sent instead of the policy's), tags (edge in mm: which tags the camera sees), left_mm (left arm base displaced, in the axes of its base), arm_mm ([left, right] mm in world axes), until (stop after n controls); late ([fingers, wrists] controls that every command arrives late, on top of the lags);
even 1: without the 3 % of pictures with triple error; guard 1: finger commands kept within 0.30 rad of the reading and 0.15 rad per control, result finger = more than 0.35 rad apart, as on the robot;
each case also writes hands.npz: finger command and angle, block in the reference frame, finger forces on the block,
result refused: the controller did not accept a target, which ends the session on the robot (joint limits; room_deg = what was left, contacts = robot touching itself or the desk, mm).
lim (arm.max_tracking_error_rad in degrees, 5 on the robot; the robot stops there, here it only shows in lead.first_s). lead: command minus measured arm joint, rad; the real controller stops above .0873."""
import sys, os, json, time, types, numpy as np, torch, mujoco
sys.path.insert(0, os.environ['LAB_CAND_DIR']); from lab_cand import *; import multiprocessing as mp
sys.path.insert(0, str(Path("/DATA/dexgym/wristobs/code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy"))); import pose_core as C
from dexgym.tasks.direct.bimanual_hoi_s0 import mdp
from dexgym.tasks.direct.bimanual_hoi_s0.perception import project_abd
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import load_v1g_actor
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import action_scales_for_saved_contract
REAL_BLOCK, NOMINAL_BLOCK = np.array([49.95, 49.95, 99.87]), np.array([50., 50., 100.])
unit = lambda r: (lambda v: v/np.linalg.norm(v))(r.normal(size=3)); t32 = lambda x: torch.as_tensor(np.asarray(x, np.float32))[None]
FIT = np.array([.008]*4+[.018]*3+[.008]*4+[.027]*3)   # wrist lag behind the command on the robot: 114/124 mm-path and 126/128 rotation ms (left/right)
AXES = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1.]])   # block axes of the localizer's own model, any of the 8 equal ones will do


class Training:
    """The same control with the training repository's functions."""
    def __init__(self, actor, action, model, ref):
        from dexgym.tasks.direct.bimanual_hoi_s0.physics import Layout
        l = Layout(model); self.actor, self.action, self.ref = actor, action, ref; self.lower, self.upper = t32(l.lower)[0], t32(l.upper)[0]; self.g = t32(model.opt.gravity); self.progress = mdp.reset_progress(torch.zeros(1, dtype=torch.long)); self.h = None
    def step(self, q, qd, wrist, twist, seen, pending):
        r = self.ref; n = r.num_states; one = torch.zeros(1); st = mdp.TrackingState(t32(q), t32(qd), t32(wrist), t32(twist), t32(np.zeros(7)), t32(np.zeros(6)), None, None, object_in_wrist=t32(seen)); self.h = mdp.reset_history(st) if self.h is None else self.h
        i = int(mdp.next_goal_index(self.progress, n)); F = mdp.goals_ahead(self.progress, n)[0].numpy(); goal = mdp.TrackingGoal(t32(r.q_ref[i]), t32(r.wrist_pose_ref[i]), t32(r.object_pose_ref[i]), t32(np.zeros(6)), None, one, (t32(r.q_ref[F]), t32(r.wrist_pose_ref[F]), t32(r.object_pose_ref[F])), None if getattr(r, 'finger_squeeze', None) is None else t32(r.finger_squeeze[i]))
        obs = mdp.wrist_observation(st, goal, self.h, self.g); act = self.actor.simulation_action(obs); dec = mdp.decode_action(act, goal, self.h, self.lower, self.upper, self.action, progress=self.progress); self.h = mdp.commit_history(self.h, dec)
        self.progress = dataclasses.replace(self.progress, cursor=torch.tensor([i]), steps=self.progress.steps+1); ch = dec.issued.finger_q-pending; self.pending = project_abd(pending+(2/3)*torch.where(ch.abs() < .02, 0., ch), (.31, .2))
        return obs[0].numpy(), act[0].numpy(), np.r_[dec.issued.wrist_pose[0].numpy().ravel(), self.pending[0].numpy()]


def load_export():
    import importlib.util as iu
    x = iu.spec_from_file_location('export_bag', rp.TELEOP/'test/replay/export_bag.py'); m = iu.module_from_spec(x); x.loader.exec_module(m); return m


def lab(j):
    _, model, _, _ = S['scene']; b = j['bundle'] or S['bundle']; D0 = C.Bundle(b).d; ref = types.SimpleNamespace(num_states=len(D0['q_ref']), q_ref=D0['q_ref'], wrist_pose_ref=D0['wrist_ref'], object_pose_ref=D0['object_ref'], finger_squeeze=D0['finger_squeeze']) 
    if j['vel'] or j['lim']:
        def profile(out, overlays, base=rp.field_profile):
            r = base(out, overlays); v = j['vel'] or 35; r.update({'arm.analytic_sdk_velocity_ratio': v, 'arm.max_command_rate_rad_sec': np.radians(1.8*v*.9), 'arm.max_tracking_error_rad': np.radians(j['lim'] or 5.)}); mod = S.setdefault('export', load_export()); out.write_text(mod.configuration(r)); return r
        keep, rp.field_profile = rp.field_profile, profile
        try: L = Lab(S['out']/j['name'], mu=j['mu'])
        finally: rp.field_profile = keep
    else: L = Lab(S['out']/j['name'], mu=j['mu'])
    L.p.delay = np.array(L.p.delay)+(j['slow']*np.tile([0, 0, 0, 0, 1, 1, 1], 2) if isinstance(j['slow'], (int, float)) else FIT if j['slow'] == 'fit' else np.array(j['slow'])); limit = np.radians(j['lim'] or 5.); lead, path = [], []; br_step = L.br.step
    arms = []
    def step_lead(q, tcp, dt): r = br_step(q, tcp, dt); lead.append(np.abs(r[0]-q)); arms.append(np.r_[r[0], q]); return r
    L.br.step = step_lead; p = L.p; hands, cubes, force = [], [], []
    if j.get('hkp'):
        for a, x in zip(p.hand_act, np.resize(j['hkp'], 40)): p.m.actuator_gainprm[a, 0] *= x; p.m.actuator_biasprm[a, 1] *= x   # one factor, or 4 (joints 1-4 of every finger), or 40
    if j.get('hkv'):                         # factor on the finger damping: one, [left, right] or 40. The robot's fingers follow a command with a time constant of about 15-25 ms, the lab's right hand with 40-140 ms
        for q, x in zip(p.hand_act, np.repeat(j['hkv'], 20) if np.size(j['hkv']) == 2 else np.resize(j['hkv'], 40)): p.m.actuator_biasprm[q, 2] *= x
    if j.get('amps'):                        # motor current limit in A: the robot gives 10 A/rad (14 at every third joint) and stops at 1.5 A
        for i, a in enumerate(p.hand_act): x = p.m.actuator_gainprm[a, 0]*j['amps']/(14 if i % 4 == 2 else 10); k = p.m.actuator_trnid[a, 0]; p.m.actuator_forcerange[a] = np.clip(p.m.actuator_forcerange[a], -x, x)
    if j.get('hfric'):                       # gear friction of the fingers, times what the robot showed (hfric.json: deg of command error, from recorded motor currents of 2026-12-11)
        deg = j['hfric'] if np.ndim(j['hfric']) else j['hfric']*np.array(json.loads((Path("/DATA/dexgym/wristobs/code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy")/'hfric.json').read_text()))   # or 40 numbers: deg of command error
        for a, x in zip(p.hand_act, deg): p.m.dof_frictionloss[p.m.jnt_dofadr[p.m.actuator_trnid[a, 0]]] = np.radians(x)*p.m.actuator_gainprm[a, 0]
    if j.get('spring'):                      # [40 slopes in deg of command error per deg, 40 rest angles in deg]: glove and cables pull a joint towards its rest angle (measured in the air 2026-12-24)
        for a, k, x in zip(p.hand_act, *j['spring']): g = p.m.actuator_trnid[a, 0]; p.m.jnt_stiffness[g] = k*p.m.actuator_gainprm[a, 0]; p.m.qpos_spring[p.m.jnt_qposadr[g]] = np.radians(x)
    if np.any(j.get('hlag')):                # one delay, or [left, right]
        hq, push0, back = [], p.push, [int(round(x/TICK)) for x in np.resize(j['hlag'], 2)]
        def push(t, arm, hand): hq.append(np.array(hand)); push0(t, arm, np.concatenate([hq[max(len(hq)-1-k, 0)][20*i:20*i+20] for i, k in enumerate(back)]))
        p.push = push
    if j.get('zero') is not None:            # deg by which the fingers really stand more closed than their encoders say: one number for all bending joints, or 40
        z = np.radians(np.array(j['zero']) if np.ndim(j['zero']) else float(j['zero'])*np.tile([1, 0, 1, 1], 10)); push2 = p.push
        p.push = lambda t, arm, hand: push2(t, arm, np.array(hand)+z); true_q = p.hand_q; p.hand_q = lambda: true_q()-z   # the encoders do not see it
    if j.get('hold'):                       # [from control, to control, {joint: deg}]: something holds these joints off their command for a while; encoders and policy see it
        h0, h1, hd = j['hold']; hz = np.zeros(40); [hz.__setitem__(int(k), np.radians(v)) for k, v in hd.items()]; push3 = p.push
        p.push = lambda t, arm, hand: push3(t, arm, np.array(hand)+hz*(h0 <= len(hands) < h1)*min(1, (len(hands)-h0+1)/5))
    if j.get('hbias'):                       # the hand stays this far short of its command (measured on the robot at rest)
        off, push1 = float(j['hbias'])*np.array(S['hbias']), p.push
        p.push = lambda t, arm, hand: push1(t, arm, np.array(hand)-off)
    kb = p.m.body('cube1').id                 # block of the asked edges, by default the real ones
    for g in range(p.m.ngeom):
        if p.m.geom_bodyid[g] == kb: p.m.geom_size[g] += (np.array(j.get('size') or REAL_BLOCK)-NOMINAL_BLOCK)*5e-4; h = np.maximum(p.m.geom_size[g], NOMINAL_BLOCK*5e-4); p.m.geom_aabb[g, 3:] = h; p.m.geom_rbound[g] = np.linalg.norm(h); v = p.m.body_bvhadr[kb]; p.m.bvh_aabb[v:v+p.m.body_bvhnum[kb], 3:] += np.maximum(h-NOMINAL_BLOCK*5e-4, 0)
    if j.get('left_mm'):                     # left arm really stands elsewhere than the model says
        k = p.m.jnt_bodyid[p.m.dof_jntid[p.m.jnt_dofadr[p.m.actuator_trnid[p.arm_act[0], 0]]]]; p.m.body_pos[k] += 1e-3*np.array(j['left_mm'])
    if j.get('arm_mm'):                      # [left, right] mm in the lab's world axes: where the arms really stand against where the controller believes them (robot 2026-12-23: left minus right about [1, 2.6, 4.2])
        d0 = mujoco.MjData(p.m); mujoco.mj_kinematics(p.m, d0)
        for h, x in zip((0, 7), j['arm_mm']):
            k = p.m.jnt_bodyid[p.m.actuator_trnid[p.arm_act[h], 0]]; p.m.body_pos[k] += d0.xmat[p.m.body_parentid[k]].reshape(3, 3).T@(1e-3*np.array(x))
    if j.get('tors'):                        # soft finger pads: the contact also resists turning about its normal (radius in m, x normal force); tors 2nd value: rolling
        t = np.resize(j['tors'], 2) if np.ndim(j['tors']) else np.array([j['tors'], 0.]); hand = p.m.geom_priority == 1; p.m.geom_condim[hand] = 6 if t[1] else 4; p.m.geom_friction[hand, 1:] = t
    if j.get('glove'):                       # [mm on the capsules, mm on the finger tips]: thicker fingers, as a contact margin of the hand geoms
        for g in range(p.m.ngeom):
            n = mujoco.mj_id2name(p.m, mujoco.mjtObj.mjOBJ_GEOM, g) or ''
            if n[:2] in ('l_', 'r_') and n.endswith('_col') and (p.m.geom_contype[g] or p.m.geom_conaffinity[g]): p.m.geom_margin[g] = j['glove'][int(n.endswith('link4_col'))]/1000; p.m.geom_gap[g] = 0
    if j.get('by_name'):                     # {name prefix: [sliding friction, torsional friction m]} for some hand geoms only, e.g. l_, r_, r_finger1
        for k, (u, t) in j['by_name'].items():
            for g in range(p.m.ngeom):
                if p.m.geom_priority[g] == 1 and (mujoco.mj_id2name(p.m, mujoco.mjtObj.mjOBJ_GEOM, g) or '').startswith(k): p.m.geom_friction[g, 0] = u; t and (p.m.geom_condim.__setitem__(g, 4), p.m.geom_friction.__setitem__((g, 1), t))
    if j.get('impratio'): p.m.opt.impratio = j['impratio']   # below the lab's 10 the contact gives way sideways: the block lags and creeps behind the finger (loose glove, soft knobs)
    if j.get('skin'):                        # [impedance at the surface, depth in mm]: the outer layer of the fingers gives way, from there on as hard as before; same outline
        for g in range(p.m.ngeom):
            if p.m.geom_priority[g] == 1 and '_finger' in (mujoco.mj_id2name(p.m, mujoco.mjtObj.mjOBJ_GEOM, g) or ''): p.m.geom_solimp[g, :3] = j['skin'][0], .95, j['skin'][1]/1000
    if j.get('soft'):                        # softer pads: contact time constant in s
        p.m.geom_solref[p.m.geom_priority == 1, 0] = j['soft']
    if j.get('grams'):                       # mass of the block (default 69.7 g, the slicer's estimate, never weighed)
        k = j['grams']/1000/p.m.body_mass[L.cb]; p.m.body_mass[L.cb] *= k; p.m.body_inertia[L.cb] *= k
    if j.get('cmu'):
        for g in L.cg: p.m.geom_friction[g, 0] = j['cmu']
    names = [f'{x}_{f}' for x in 'lr' for f in ('thumb', 'index', 'middle', 'ring', 'pinky')]
    felt = {}                                    # friction the solver really used between the block and each finger
    def grip():
        out = np.zeros(22); c6 = np.zeros(6)   # normal force per finger, N (10 = palms and others), then the deepest contact per finger, mm
        for i in range(p.d.ncon):
            c = p.d.contact[i]; a, b = (p.m.body(p.m.geom_bodyid[g]).name for g in (c.geom1, c.geom2))
            if 'cube1' in (a, b): mj.mj_contactForce(p.m, p.d, i, c6); o = b if a == 'cube1' else a; k = next((k for k, x in enumerate(names) if o.startswith(x)), 10); out[k] += c6[0]; out[11+k] = max(out[11+k], -1000*c.dist); felt.setdefault(k, set()).add(round(float(c.friction[0]), 3))
        return out
    d, m = p.d, p.m; q0, w, o = ref.q_ref, ref.wrist_pose_ref, ref.object_pose_ref; rng = np.random.default_rng(j['seed']); er = np.random.default_rng([j['seed'], 5])
    W = D0['world_from_reference'].astype(float); T0 = [W@mat(w[0, s]) for s in range(2)]; hR = [Rot.from_matrix(L.hw[s][:3, :3]) for s in range(2)]
    cam = np.array(S['cal']['T_simworld_camera']); core = C.Core(b, camera=cam, correction=j.get('correct'), axes=AXES, max_age_ms=j['max_age_ms'], far=j['far'])
    if j.get('gate'):
        g_=j['gate']; pb_=C.Policy(C.Bundle(g_['b'])); act0_=core.policy.act; ix_=np.array(g_['idx'],int); lo_,hi_=g_.get('from',0),g_.get('to',10**6)
        def act_(obs):
            y=np.array(act0_(obs)); k_=core.policy.step_n or 0
            if lo_<=k_<hi_: pb_.step_n=k_; y[ix_]=pb_.act(obs)[ix_]
            return y
        core.policy.act=act_
    assert abs(core.g.W-W).max() < 1e-9 and abs(W-L.world(w[0], *(lambda x: (x[0], x[1:]))(core.b.info.get('placement', [180, 0, .02, .2])))).max() < 2e-6
    core.g.base_camera = np.stack([b@tf(unit(er)*j['cal_mm']/1000, Rot.from_rotvec(unit(er)*np.radians(j['cal_deg'])).as_matrix()) for b in core.g.base_camera])
    fk = max(np.abs(core.g.base_wrist(s, p.arm_q()[7*s:7*s+7])-inv(L.Wb[s])@p.poses(p.wrist_ids)[s]).max() for s in range(2)); bridge = max(np.abs((np.vstack([L.br.fk(s, p.arm_q()[7*s:7*s+7]), [0, 0, 0, 1]])@core.b.d['tcp_from_wrist'][s])-core.g.base_wrist(s, p.arm_q()[7*s:7*s+7])).max() for s in range(2))
    flip = [core.cube.sym[j['flip']]]; bias = (er.normal(size=3)*.002, er.normal(size=3)*np.radians(2)); lost = [0]; queue = []; next_pic = [0.]; ns = lambda t: 10**18+int(round(t*1e9)); sent = [0]; run0 = [None]
    def pictures():
        """camera and localizer: a picture now and then, its pose arrives later, stamped with the time of the picture"""
        t = L.t
        if t+1e-9 >= next_pic[0]:
            next_pic[0] = max(next_pic[0]+1/j['hz'], t); X = inv(cam)@L.cube()
            if er.random() < j['loss']/j['hz'] and t > lost[0]: lost[0] = t+er.uniform(*j['gap_s'])
            late = t-run0[0]-j['wrong'][0] if j['wrong'] and run0[0] is not None else -1.
            if t >= lost[0] and not (j['wrong'] and 0 <= late < j['wrong'][1]):
                if j['wrong'] and 0 <= late-j['wrong'][1] < j['wrong'][2]: X = tf(X[:3, 3]+np.array([.18, .2, .15]), X[:3, :3])
                if j['noise']:   # position 3.6/7.8/35 mm and rotation 4.4/8.9/23 deg at 50/90/99 %
                    f = 3. if er.random() < .03 and not j.get('even') else 1.; X = X@tf(np.zeros(3), Rot.from_rotvec([0, 0, np.radians(10*er.normal()*(er.random() < .04)+5*np.sin(t*2.1+j['seed']))]).as_matrix()) if j.get('spin') else X; X = tf(X[:3, 3]+(bias[0]+er.normal(size=3)*.0022)*f, Rot.from_rotvec(bias[1]+er.normal(size=3)*np.radians(2.6)*f).as_matrix()@X[:3, :3])
                X = X.copy(); X[:3, :3] = X[:3, :3]@AXES.T@flip[0]; queue.append((t+er.uniform(*j['age_ms'])/1000, ns(t), C.pose7(X)))
        while queue and queue[0][0] <= t+1e-9: _, st, x = queue.pop(0); sent[0] += 1; core.cube.pose(st, x, core.cube.frame, ns(t))
    def feedback():
        a = p.arm_q()
        for s in range(2): core.cube.joints(s, ns(L.t), a[7*s:7*s+7])
    tick0 = L.tick
    def tick(X, fc): tick0(X, fc); feedback(); pictures()
    for k in range(1375):
        u = rp.min_jerk(min(1., (k+1)/1000)); d.qpos[L.cq:L.cq+7] = (0, 2, .5, 1, 0, 0, 0); d.qvel[L.cv:L.cv+6] = 0
        tick0([tf((1-u)*L.hw[s][:3, 3]+u*T0[s][:3, 3], Slerp([0, 1], Rot.concatenate([hR[s], Rot.from_matrix(T0[s][:3, :3])]))(u).as_matrix()) for s in range(2)], (1-u)*p.home_hand+u*q0[0])
    next_pic[0] = L.t; a, b = unit(rng), unit(rng); R0 = W@mat(o[0]); g = tf(R0[:3, 3]+a*j['mm']/1000, Rot.from_rotvec(b*np.radians(j['deg'])).as_matrix()@R0[:3, :3])
    if j.get('start'): g = R0@tf(np.array(j['start'][:3])/1000, Rot.from_rotvec(np.radians(j['start'][3:])).as_matrix())   # offset in block axes, as measured on the robot
    u = W[:3, :3]@DIRS[2]; L.setcube(tf(g[:3, 3]+u*.07, g[:3, :3])); feedback()
    for k in range(500): L.op = tf(g[:3, 3]+u*.07*(1-min(1., k*TICK/1.6)), g[:3, :3]); tick(T0, q0[0])
    L.op = None
    for k in range(375): tick(T0, q0[0])
    e = core.cube.error(); shown = [round(e['mm'], 1), round(e['deg'], 1)]; settled = [round(x, 1) for x in err(L.cube(), R0)]; tr = Training(S['actor'], S['action'], model, ref); core.reset(q0[0]); run0[0] = L.t; prep = int((np.stack(L.dg)[:, :, ACC] < .5).any(1).sum()); lead.clear(); arms.clear(); pend = t32(q0[0]); n = core.total; E, D, ms, gap, ages = [], [], [], [], []; why = 'end'; bad = held = 0
    ev = np.random.default_rng([j['seed'], 77]); times = sorted(int(t) for t in ev.integers(20, n-50, 3)); W6 = [np.r_[unit(ev)*j['force'], unit(ev)*j['torque']] for _ in times]; now = [None]; mj_step = mj.mj_step; L_adv = L.adv
    def adv(dur):
        if now[0] is None: return L_adv(dur)
        tgt = now[0]
        def step(mm, dd): dd.xfrc_applied[L.cb] = tgt; mj_step(mm, dd)
        mj.mj_step = step
        try: L_adv(dur)
        finally: mj.mj_step = mj_step
    L.adv = adv
    pull = j.get('pull')                     # [block poses recorded on the robot, controls they are late, control]: springs draw the block along the robot's path until that control, then let go;
    if pull:                                 # pull.npy: the force (N) and torque (Nm, world axes) that took, which is what the simulated hands do not do to the block
        road = np.load(pull[0]); goal_x, pulled, spent = [None], [], []; adv0 = L.adv; mass, turn = p.m.body_mass[L.cb], .4
        def adv(dur):
            if goal_x[0] is None: return adv0(dur)
            step0 = mj.mj_step
            def step(mm, dd):
                x = goal_x[0]; R = dd.xmat[L.cb].reshape(3, 3); f = 300*(x[:3, 3]-dd.xpos[L.cb])-2*np.sqrt(300*mass)*dd.qvel[L.cv:L.cv+3]; t = turn*Rot.from_matrix(x[:3, :3]@R.T).as_rotvec()-.0068*(R@dd.qvel[L.cv+3:L.cv+6])
                dd.xfrc_applied[L.cb] = np.r_[f, t]; spent.append(dd.xfrc_applied[L.cb].copy()); step0(mm, dd); dd.xfrc_applied[L.cb] = 0
            mj.mj_step = step
            try: adv0(dur)
            finally: mj.mj_step = step0
        L.adv = adv
    rec = np.load(j['replay']) if j.get('replay') else None
    if j.get('wrist') and rec is not None:   # each hand really stands this far off: [left, right], each mm and deg in its own wrist frame
        for s, x in enumerate(j['wrist']):
            o1 = tf(np.array(x[:3])/1000, Rot.from_rotvec(np.radians(x[3:])).as_matrix()); rec[:, 7*s:7*s+7] = [C.pose7(mat(y)@o1) for y in rec[:, 7*s:7*s+7]]
    last = None; view = []; side = j.get('tags'); grid = np.linspace(-.5, .5, 5)   # tags: edge of a square tag in mm near both ends of the four long faces; share of it the camera can see
    def tags():
        X, eye, out, hit = L.cube(), cam[:3, 3], np.zeros((4, 2)), np.zeros(1, np.int32)
        for f, (n, t) in enumerate((((1, 0), (0, 1)), ((0, 1), (1, 0)), ((-1, 0), (0, 1)), ((0, -1), (1, 0)))):
            for e in range(2):
                for g in grid:
                    for h in grid:
                        q = np.r_[np.array(n)*.0255+np.array(t)*g*side/1000, (2*e-1)*(.047-side/2000)+h*side/1000]; w = X[:3, :3]@q+X[:3, 3]; v = w-eye; r = np.linalg.norm(v)
                        if -(X[:3, :3]@np.r_[n, 0.])@v/r < .3: continue
                        z = mujoco.mj_ray(m, d, eye, v/r, None, 1, L.cb, hit); out[f, e] += z < 0 or z > r-.002
        return out/len(grid)**2
    true, seen_obs = [], []; qf, qw = [], []; left, got, frozen, mrng = 0, None, None, np.random.default_rng([j.get('seed', 0), 99])
    with torch.inference_mode():
        for k in range(min(n, j.get('until') or n)):
            if j['flip'] and k == n//2: flip[0] = core.cube.sym[(j['flip']+3) % 8]
            why = core.cube.check(ns(L.t)); t0 = L.t   # the sidecar's rule: hold the last command, go on within 2 s
            while k and why and L.t-t0 < 2.:
                core.state.update(p.arm_q(), p.hand_q(), [ns(L.t)]*2, [ns(L.t)]*2); held += 1
                for _ in range(5): tick([W@mat(x) for x in r['cmd'][:14].reshape(2, 7)], r['cmd'][14:])
                why = core.cube.check(ns(L.t))
            t0 = time.perf_counter()
            try: r = core.step(p.arm_q(), p.hand_q(), [ns(L.t)]*2, [ns(L.t)]*2, ns(L.t))
            except RuntimeError as x: why = str(x); break
            if j.get('replay') and k < j.get('replay_until', 10**6):   # the commands recorded on the robot instead of the policy's: only the contact differs; from replay_until on the policy takes over
                if k >= len(rec): break
                r = dict(r, cmd=rec[k].copy())
            elif j.get('replay_keep') and k < len(rec): r = dict(r, cmd=r['cmd'].copy()); r['cmd'][j['replay_keep'][0]:j['replay_keep'][1]] = rec[k][j['replay_keep'][0]:j['replay_keep'][1]]   # this part of the command stays the robot's: 0 left wrist, 7 right wrist, 14 left fingers, 34 right fingers, 54
            ms.append(1e3*(time.perf_counter()-t0)); path.append((L.t, *r['cmd'][:14], *np.ravel(r['wrist']))); q = np.clip(p.hand_q()+core.zero, core.policy.range[:, 0]+1e-6, core.policy.range[:, 1]-1e-6)
            obs, act, cmd = tr.step(q, r['qd'], r['wrist'], r['twist'], r['seen'], pend); pend = tr.pending; dw = cmd[:14].reshape(2, 7); rw = r['cmd'][:14].reshape(2, 7); dq = np.degrees(2*np.arccos(np.clip(np.abs((dw[:, 3:]*rw[:, 3:]).sum(1)), 0, 1))).max()
            D.append((np.abs(obs-r['obs']).max(), np.abs(act-r['action']).max(), 1000*np.abs(dw[:, :3]-rw[:, :3]).max(), dq, np.abs(cmd[14:]-r['cmd'][14:]).max())); ages.append(r['cube_age_ms'])
            now[0] = next((x for t, x in zip(times, W6) if t <= k < t+15), None) if j['force'] or j['torque'] else None
            if j['hit'] and k in times: d.qvel[L.cv:L.cv+3] += unit(ev)*j['hit']; d.qvel[L.cv+3:L.cv+6] += unit(ev)*j['hit']*20
            if j['ahead']:   # send the wrists where the reference is a few controls later, position and rotation separately
                rw = rw.copy(); g1 = r['goal']; gp, gr = (min(g1+x, len(w)-1) for x in j['ahead'])
                for s in range(2): rw[s, :3] += w[gp, s, :3]-w[g1, s, :3]; rw[s, 3:] = (Rot.from_quat(w[gr, s, 3:])*Rot.from_quat(w[g1, s, 3:]).inv()*Rot.from_quat(rw[s, 3:])).as_quat()
            X = [W@mat(x) for x in rw]
            fingers = r['cmd'][14:]; stop = 0
            if j.get('guard'): fingers = np.clip(fingers, last-.15, last+.15) if last is not None else fingers; m0 = p.hand_q(); w0 = j.get('clamp') or .30; fingers = np.clip(fingers, m0-w0, m0+w0); last = fingers   # session.py r3_fingers
            if j.get('mask'):                # random action masking [probability, joints of both hands together, longest]: they keep the last command they got
                left = max(left-1, 0)
                if not left and mrng.random() < j['mask'][0]: left = int(mrng.integers(1, j['mask'][2]+1)); frozen = mrng.permutation(40)[:int(j['mask'][1])]
                if left and got is not None: fingers = fingers.copy(); fingers[frozen] = got[frozen]
                got = fingers.copy()
            if j.get('late'):
                lf, lw = j['late']; qf.append(fingers.copy()); qw.append(X); fingers, X = qf[len(qf)-1-lf] if len(qf) > lf else q0[0], qw[len(qw)-1-lw] if len(qw) > lw else T0
            if pull: goal_x[0] = W@mat(road[min(k+1+pull[1], len(road)-1)]) if k < pull[2] else None; spent.clear()
            for _ in range(5): tick(X, fingers); stop = max(stop, np.abs(fingers-p.hand_q()).max())
            if j.get('guard') and stop > .35: why = 'finger'; break                                              # the controller's own limit
            if pull: pulled.append(np.mean(spent, 0) if spent else np.zeros(6))
            if j.get('obs'): seen_obs.append(np.r_[r['obs'], r['action']].astype(np.float32))   # what the policy saw and wanted, its 1199 columns and its action
            if j.get('truth'): iw = inv(W); true.append(np.r_[d.qpos[[p.m.jnt_qposadr[p.m.actuator_trnid[a, 0]] for a in p.hand_act]], *[C.pose7(iw@x) for x in p.poses(p.wrist_ids)], C.pose7(iw@L.cube()), r['goal']])
            why = 'end'; L.odd(); hands.append(np.r_[r['cmd'][14:], p.hand_q()]); cubes.append(C.pose7(inv(W)@L.cube())); force.append(grip()); E.append(err(L.cube(), W@mat(o[r['goal']]))); gap.append(np.abs(r['cmd'][14:]-p.hand_q()).max()); view.append(tags()) if side else None; bad = bad+1 if E[-1][0] > 100 or E[-1][1] > 90 else 0
            if bad >= 10: why = 'lost'; break
            no = np.flatnonzero(~(np.stack(L.dg[-5:])[:, :, ACC] > .5).all(1))
            if len(no): why = 'refused'; break      # the robot's controller ends the session at the first refused target
    if pull: np.save(S['out']/j['name']/'pull.npy', np.array(pulled))
    if j.get('obs'): np.save(S['out']/j['name']/'obs.npy', np.array(seen_obs))
    if j.get('truth'): np.save(S['out']/j['name']/'truth.npy', np.array(true))   # per control: real finger angles 40, real wrists 2x7 and block 7 in the reference frame, goal frame
    E, D = np.array(E), np.array(D); np.save(S['out']/j['name']/'path.npy', np.array(path)); np.save(S['out']/j['name']/'tags.npy', np.array(view)) if side else None; np.savez(S['out']/j['name']/'hands.npz', hands=np.array(hands), cube=np.array(cubes), force=np.array(force), err=E); np.save(S['out']/j['name']/'arms.npy', np.array(arms, np.float32)); H = np.array(lead); top = H.max(1); over = np.flatnonzero(top > limit)
    a = np.degrees(np.array(arms)[:, :14]).reshape(-1, 2, 7); room = round(float(min(np.degrees(np.minimum(np.array(arms)[:, :14]-np.resize(L.lo, 14), np.resize(L.hi, 14)-np.array(arms)[:, :14])).min()-8, (110.5-1.025*np.abs(a[..., 5])-np.abs(a[..., 6])).min())), 1)   # degrees left to what the controller refuses
    return dict(j, result=why, complete=why == 'end', refused_prep=prep, room_deg=room, contacts=L.bad, ran_s=round(len(E)/50, 1), settled=settled, shown=shown, pos_med=round(float(np.median(E[:, 0])), 1), rot_med=round(float(np.median(E[:, 1])), 1), end=[round(float(x), 1) for x in E[-25:].mean(0)], gap_max=round(float(max(gap)), 2), stop=L.stop,
        fk_mm=round(float(fk*1000), 5), bridge_mm=round(float(bridge*1000), 5), diff=dict(zip(('obs', 'action', 'wrist_mm', 'wrist_deg', 'finger_rad'), [float('%.2g' % x) for x in D.max(0)])), step_ms=[round(float(np.percentile(ms, x)), 2) for x in (50, 99, 100)], age_ms=[round(float(np.percentile(ages, x)), 1) for x in (5, 50, 95, 100)], lead=dict(max=round(float(top.max()), 3), p99=round(float(np.percentile(top, 99)), 3), first_s=round(over[0]*TICK, 2) if len(over) else None, share=round(float((top > limit).mean()), 4), joint=int(H.max(0).argmax()), joints=H.max(0).round(3).tolist(), over={str(x): int((np.diff(np.r_[0, top > x]) > 0).sum()) for x in (.0873, .1, .12, .14, .1745)}), counts=dict(core.cube.counts), sent=sent[0], held=held, mu_contact={str(k): sorted(v) for k, v in sorted(felt.items())})


def job(j):
    torch.set_num_threads(1)
    try: return lab(j)
    except Exception:
        import traceback; return dict(j, error=traceback.format_exc()[-1500:])


def step_after_forward(m, d):
    """mj_step for a state on which mj_forward was just called (Lab.adv does so in every substep, only applied forces change in between): same result to the last bit, without computing
    positions, contacts and velocities a second time."""
    mujoco.mj_checkPos(m, d); mujoco.mj_checkVel(m, d); mujoco.mj_forwardSkip(m, d, mujoco.mjtStage.mjSTAGE_VEL, 0); mujoco.mj_checkAcc(m, d); mujoco.mj_implicit(m, d)


def share_model():
    """Compile the lab model once, before the workers are forked. Every case gets a worker of its own (maxtasksperchild=1), which changes only its own pages of it: 0.2-0.3 GB per worker instead of 2.5."""
    import ctypes, gc
    model = mujoco.MjModel.from_xml_path(os.fspath(LAB)); assert model.opt.integrator == mujoco.mjtIntegrator.mjINT_IMPLICITFAST and not model.opt.enableflags
    shim = types.ModuleType('mujoco'); shim.__dict__.update(mujoco.__dict__); shim.MjModel = types.SimpleNamespace(from_xml_path=lambda p: model if p == os.fspath(LAB) else mujoco.MjModel.from_xml_path(p)); rp.mujoco = shim
    mj.mj_step = step_after_forward; gc.collect(); ctypes.CDLL('libc.so.6').malloc_trim(0); gc.freeze()


S = {}; ACC = rp.DIAG.index('accepted')
if __name__ == '__main__':
    import dataclasses
    actor, meta = load_v1g_actor(Path(sys.argv[1])); out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
    S.update(hbias=json.loads(Path("/DATA/dexgym/wristobs/code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy/check_sim.py").with_name('hbias.json').read_text()), out=out, bundle=sys.argv[2], actor=actor.cpu().eval(), action=action_scales_for_saved_contract(meta['physical_identity']['action']), scene=open_cube1_scene(Path(os.environ['LIBRARY']), os.environ['CLIP'], None, Path(os.environ['Q'])), cal=json.loads(Path("/DATA/dexgym/wristobs/code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy/check_sim.py").with_name('camera_example.json').read_text()))
    J = [dict(dict(mm=5, deg=5, seed=0, mu=.4, age_ms=[30, 45], hz=60, noise=0, loss=0, flip=0, force=0, torque=0, hit=0, cal_mm=0, cal_deg=0, max_age_ms=600, gap_s=[.1, .3], wrong=None, far=.15, vel=None, slow=0., lim=None, bundle=None, ahead=None), **j) for j in json.loads(sys.argv[5])]; R = []; t = time.time(); share_model()
    with mp.get_context('fork').Pool(int(sys.argv[4]), maxtasksperchild=1) as pool:   # one case per process: the shared model must be untouched
        for r in pool.imap_unordered(job, J): R.append(r); json.dump(R, open(out/f'{os.environ.get("PART", "cases")}.json', 'w')); print(json.dumps(r) if 'error' not in r else r['error'], flush=True)
    print(sum(r.get('complete', False) for r in R), '/', len(R), round(time.time()-t), 's')
