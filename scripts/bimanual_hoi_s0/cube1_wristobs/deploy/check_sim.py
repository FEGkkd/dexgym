"""The robot-side code (pose_core, NumPy) flying the sim2sim lab: only joint feedback and delayed camera poses go in, as on the robot.
At every control the training code gets the same inputs and must give the same 1199 columns, action and command.
usage (training machine, TRAJ=new1, through ../sim2sim/run.sh): check_sim.py ACTOR.pt BUNDLE.npz OUT_DIR WORKERS 'JSON list of cases'
case: name, mm, deg, seed (placement); age_ms [lo, hi] picture-to-arrival, hz pictures per second, noise 0/1 (measured tracker errors), loss (chance per second),
flip (start orientation, 0-7, plus one localizer flip during the run), force, torque, hit (three pushes), cal_mm/cal_deg (hand-eye error), jitter_ms."""
import sys, os, json, time, numpy as np, torch
sys.path.insert(0, os.environ['LAB_CAND_DIR']); from lab_cand import *; import multiprocessing as mp
sys.path.insert(0, str(Path(__file__).resolve().parent)); import pose_core as C
from dexgym.tasks.direct.bimanual_hoi_s0 import mdp
from dexgym.tasks.direct.bimanual_hoi_s0.perception import project_abd
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import load_v1g_actor
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import action_scales_for_saved_contract
unit = lambda r: (lambda v: v/np.linalg.norm(v))(r.normal(size=3)); t32 = lambda x: torch.as_tensor(np.asarray(x, np.float32))[None]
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


def lab(j):
    _, model, ref, _ = S['scene']; L = Lab(S['out']/j['name'], mu=j['mu']); p = L.p; d, m = p.d, p.m; q0, w, o = ref.q_ref, ref.wrist_pose_ref, ref.object_pose_ref; rng = np.random.default_rng(j['seed']); er = np.random.default_rng([j['seed'], 5])
    W = L.world(w[0], 180, (0, .02, .2)); T0 = [W@mat(w[0, s]) for s in range(2)]; hR = [Rot.from_matrix(L.hw[s][:3, :3]) for s in range(2)]
    cam = np.array(S['cal']['T_simworld_camera']); core = C.Core(S['bundle'], camera=cam, axes=AXES, max_age_ms=j['max_age_ms']); assert abs(core.g.W-W).max() < 1e-9
    core.g.base_camera = np.stack([b@tf(unit(er)*j['cal_mm']/1000, Rot.from_rotvec(unit(er)*np.radians(j['cal_deg'])).as_matrix()) for b in core.g.base_camera])
    fk = max(np.abs(core.g.base_wrist(s, p.arm_q()[7*s:7*s+7])-inv(L.Wb[s])@p.poses(p.wrist_ids)[s]).max() for s in range(2)); bridge = max(np.abs((np.vstack([L.br.fk(s, p.arm_q()[7*s:7*s+7]), [0, 0, 0, 1]])@core.b.d['tcp_from_wrist'][s])-core.g.base_wrist(s, p.arm_q()[7*s:7*s+7])).max() for s in range(2))
    flip = [core.cube.sym[j['flip']]]; bias = (er.normal(size=3)*.002, er.normal(size=3)*np.radians(2)); lost = [0]; queue = []; next_pic = [0.]; ns = lambda t: 10**18+int(round(t*1e9)); sent = [0]
    def pictures():
        """camera and localizer: a picture now and then, its pose arrives later, stamped with the time of the picture"""
        t = L.t
        if t+1e-9 >= next_pic[0]:
            next_pic[0] = max(next_pic[0]+1/j['hz'], t); X = inv(cam)@L.cube()
            if er.random() < j['loss']/j['hz'] and t > lost[0]: lost[0] = t+er.uniform(*j['gap_s'])
            if t >= lost[0]:
                if j['noise']:   # position 3.6/7.8/35 mm and rotation 4.4/8.9/23 deg at 50/90/99 %
                    f = 3. if er.random() < .03 else 1.; X = tf(X[:3, 3]+(bias[0]+er.normal(size=3)*.0022)*f, Rot.from_rotvec(bias[1]+er.normal(size=3)*np.radians(2.6)*f).as_matrix()@X[:3, :3])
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
    next_pic[0] = L.t; a, b = unit(rng), unit(rng); R0 = W@mat(o[0]); g = tf(R0[:3, 3]+a*j['mm']/1000, Rot.from_rotvec(b*np.radians(j['deg'])).as_matrix()@R0[:3, :3]); u = W[:3, :3]@DIRS[2]; L.setcube(tf(g[:3, 3]+u*.07, g[:3, :3])); feedback()
    for k in range(500): L.op = tf(g[:3, 3]+u*.07*(1-min(1., k*TICK/1.6)), g[:3, :3]); tick(T0, q0[0])
    L.op = None
    for k in range(375): tick(T0, q0[0])
    e = core.cube.error(); shown = [round(e['mm'], 1), round(e['deg'], 1)]; settled = [round(x, 1) for x in err(L.cube(), R0)]; tr = Training(S['actor'], S['action'], model, ref); core.reset(q0[0]); pend = t32(q0[0]); n = core.total; E, D, ms, gap, ages = [], [], [], [], []; why = 'end'; bad = held = 0
    ev = np.random.default_rng([j['seed'], 77]); times = sorted(int(t) for t in ev.integers(20, n-50, 3)); W6 = [np.r_[unit(ev)*j['force'], unit(ev)*j['torque']] for _ in times]; now = [None]; mj_step = mj.mj_step; L_adv = L.adv
    def adv(dur):
        if now[0] is None: return L_adv(dur)
        tgt = now[0]
        def step(mm, dd): dd.xfrc_applied[L.cb] = tgt; mj_step(mm, dd)
        mj.mj_step = step
        try: L_adv(dur)
        finally: mj.mj_step = mj_step
    L.adv = adv
    with torch.inference_mode():
        for k in range(n):
            if j['flip'] and k == n//2: flip[0] = core.cube.sym[(j['flip']+3) % 8]
            why = core.cube.check(ns(L.t)); t0 = L.t   # the sidecar's rule: hold the last command, go on within 2 s
            while k and why and L.t-t0 < 2.:
                core.state.update(p.arm_q(), p.hand_q(), [ns(L.t)]*2, [ns(L.t)]*2); held += 1
                for _ in range(5): tick([W@mat(x) for x in r['cmd'][:14].reshape(2, 7)], r['cmd'][14:])
                why = core.cube.check(ns(L.t))
            t0 = time.perf_counter()
            try: r = core.step(p.arm_q(), p.hand_q(), [ns(L.t)]*2, [ns(L.t)]*2, ns(L.t))
            except RuntimeError as x: why = str(x); break
            ms.append(1e3*(time.perf_counter()-t0)); q = np.clip(p.hand_q(), core.policy.range[:, 0]+1e-6, core.policy.range[:, 1]-1e-6)
            obs, act, cmd = tr.step(q, r['qd'], r['wrist'], r['twist'], r['seen'], pend); pend = tr.pending; dw = cmd[:14].reshape(2, 7); rw = r['cmd'][:14].reshape(2, 7); dq = np.degrees(2*np.arccos(np.clip(np.abs((dw[:, 3:]*rw[:, 3:]).sum(1)), 0, 1))).max()
            D.append((np.abs(obs-r['obs']).max(), np.abs(act-r['action']).max(), 1000*np.abs(dw[:, :3]-rw[:, :3]).max(), dq, np.abs(cmd[14:]-r['cmd'][14:]).max())); ages.append(r['cube_age_ms'])
            now[0] = next((x for t, x in zip(times, W6) if t <= k < t+15), None) if j['force'] or j['torque'] else None
            if j['hit'] and k in times: d.qvel[L.cv:L.cv+3] += unit(ev)*j['hit']; d.qvel[L.cv+3:L.cv+6] += unit(ev)*j['hit']*20
            X = [W@mat(x) for x in rw]
            for _ in range(5): tick(X, r['cmd'][14:])
            why = 'end'; E.append(err(L.cube(), W@mat(o[r['goal']]))); gap.append(np.abs(r['cmd'][14:]-p.hand_q()).max()); bad = bad+1 if E[-1][0] > 100 or E[-1][1] > 90 else 0
            if bad >= 10: why = 'lost'; break
    E, D = np.array(E), np.array(D)
    return dict(j, result=why, complete=why == 'end', ran_s=round(len(E)/50, 1), settled=settled, shown=shown, pos_med=round(float(np.median(E[:, 0])), 1), rot_med=round(float(np.median(E[:, 1])), 1), end=[round(float(x), 1) for x in E[-25:].mean(0)], gap_max=round(float(max(gap)), 2), stop=L.stop,
        fk_mm=round(float(fk*1000), 5), bridge_mm=round(float(bridge*1000), 5), diff=dict(zip(('obs', 'action', 'wrist_mm', 'wrist_deg', 'finger_rad'), [float('%.2g' % x) for x in D.max(0)])), step_ms=[round(float(np.percentile(ms, x)), 2) for x in (50, 99, 100)], age_ms=[round(float(np.percentile(ages, x)), 1) for x in (5, 50, 95, 100)], counts=dict(core.cube.counts), sent=sent[0], held=held)


def job(j):
    torch.set_num_threads(1)
    try: return lab(j)
    except Exception:
        import traceback; return dict(j, error=traceback.format_exc()[-1500:])


S = {}
if __name__ == '__main__':
    import dataclasses
    actor, meta = load_v1g_actor(Path(sys.argv[1])); out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
    S.update(out=out, bundle=sys.argv[2], actor=actor.cpu().eval(), action=action_scales_for_saved_contract(meta['physical_identity']['action']), scene=open_cube1_scene(Path(os.environ['LIBRARY']), os.environ['CLIP'], None, Path(os.environ['Q'])), cal=json.loads(Path(__file__).with_name('camera_example.json').read_text()))
    J = [dict(dict(mm=5, deg=5, seed=0, mu=.22, age_ms=[30, 45], hz=60, noise=0, loss=0, flip=0, force=0, torque=0, hit=0, cal_mm=0, cal_deg=0, max_age_ms=600, gap_s=[.1, .3]), **j) for j in json.loads(sys.argv[5])]; R = []; t = time.time()
    with mp.get_context('fork').Pool(int(sys.argv[4])) as pool:
        for r in pool.imap_unordered(job, J): R.append(r); json.dump(R, open(out/f'{os.environ.get("PART", "cases")}.json', 'w')); print(json.dumps(r) if 'error' not in r else r['error'], flush=True)
    print(sum(r.get('complete', False) for r in R), '/', len(R), round(time.time()-t), 's')
