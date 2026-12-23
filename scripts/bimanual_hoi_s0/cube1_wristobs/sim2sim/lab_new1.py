"""Wrist-frame policy (1199 columns, 50 Hz) in chris's sim2sim lab: Marvin arms + field TeleopCore controller + cube placed by the operator.
Offline only. Adapted from docs/experiments/cube_easy_start_20261222/scripts/lab_easy3.py (817 columns).
usage (training machine, TRAJ=new1, through run.sh): lab_new1.py ACTOR OUT_DIR WORKERS 'JSON list of {name, mm, deg, seed, acc, mu, cam, force, torque, hit}'
delay/period/loss (optional): another tracker than the training model, e.g. delay [2,2], period [1,1] = 50 Hz, 40 ms late.
cam=1: the policy sees the cube through the live-tracking model (DEXGYM_VISION_CUBE, 2-8 controls late); 0: exact and at once.
force/torque/hit: three random 0.3 s wrenches / velocity kicks while the policy runs."""
import sys, os, json, time, dataclasses, numpy as np, torch
sys.path.insert(0, os.environ['LAB_CAND_DIR']); from lab_cand import *; import multiprocessing as mp
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import advance, commit_history, decode_action, held, next_goal_index, object_errors, reset_history, reset_progress, START_HOLD
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import open_cube1_scene
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import load_v1g_actor
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_contract import REWARD_CONFIG, action_scales_for_saved_contract
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_evaluate import _make_env
from dexgym.tasks.direct.bimanual_hoi_s0.perception import project_abd
unit = lambda r: (lambda v: v/np.linalg.norm(v))(r.normal(size=3))
def lab(j):
    out = S['out']/j['name']; actor, action = S['actor'], S['action']; _, model, ref, _ = S['scene']; L = Lab(out, mu=j['mu']); p = L.p; d, m = p.d, p.m; m.geom_size[m.geom_bodyid == m.body('cube1').id] += (np.array(j.get('size') or (49.95, 49.95, 99.87))-(50, 50, 100))*5e-4; q, w, o = ref.q_ref, ref.wrist_pose_ref, ref.object_pose_ref; n = ref.control_intervals
    env = _make_env(model, ref, np.array([0]), 'cpu', n, reward_config=REWARD_CONFIG, action_config=action); env.perception.scale, env.perception.arm_scale = float(j['cam']), 0.
    env.reset_rigid = env.object_push = env.object_kicks = env.reset_object_noise = None; env.reset_bank, env.reset_bank_probability = None, 0.
    if not j['cam']: env.perception.config = dataclasses.replace(env.perception.config, gt_object_delay=None)
    if j.get('delay'):  # a given tracker: constant range of controls late, controls between frames, chance of a loss per second
        c = env.perception.config; env.perception.config = dataclasses.replace(c, gt_object_delay=(*j['delay'], 1.), vision=dataclasses.replace(c.vision, period_steps=tuple(j.get('period', (1., 1.))), loss_probability=j.get('loss', .12)))
    env.reset(frames=0)
    W = L.world(w[0], 180, (0, .02, .2)); iW = inv(W); T0 = [W@mat(w[0, s]) for s in range(2)]; hR = [Rot.from_matrix(L.hw[s][:3, :3]) for s in range(2)]; log, ph = [], []; hdof = L.dofs[14:]; lim = env.model.jnt_range[np.asarray(env.batch.layout.joint_ids)]
    snap = lambda k: (log.append(d.qpos.copy()), ph.append(k), L.odd()); p7 = lambda T: np.r_[T[:3, 3], Rot.from_matrix(T[:3, :3]).as_quat()]
    for k in range(1375):
        u = rp.min_jerk(min(1., (k+1)/1000)); d.qpos[L.cq:L.cq+7] = (0, 2, .5, 1, 0, 0, 0); d.qvel[L.cv:L.cv+6] = 0
        L.tick([tf((1-u)*L.hw[s][:3, 3]+u*T0[s][:3, 3], Slerp([0, 1], Rot.concatenate([hR[s], Rot.from_matrix(T0[s][:3, :3])]))(u).as_matrix()) for s in range(2)], (1-u)*p.home_hand+u*q[0]); (k % 10 == 9) and snap(0)
    rng = np.random.default_rng(j['seed']); a, b = unit(rng), unit(rng); R0 = W@mat(o[0]); g = tf(R0[:3, 3]+a*j['mm']/1000, Rot.from_rotvec(b*np.radians(j['deg'])).as_matrix()@R0[:3, :3]); u = W[:3, :3]@DIRS[j['acc']]
    L.setcube(tf(g[:3, 3]+u*.07, g[:3, :3]))
    for k in range(500): L.op = tf(g[:3, 3]+u*.07*(1-min(1., k*TICK/1.6)), g[:3, :3]); L.tick(T0, q[0]); (k % 10 == 9) and snap(1)
    L.op = None
    for k in range(375): L.tick(T0, q[0]); (k % 10 == 9) and snap(2)
    settled = err(L.cube(), R0); t32 = lambda x: torch.as_tensor(np.asarray(x, np.float32))[None]; mask = torch.ones(1, dtype=torch.bool)
    # disturbances act inside the lab physics: wrap the controller's physics advance
    ev = np.random.default_rng([j['seed'], 77]); times = sorted(int(t) for t in ev.integers(20, n-40, 3)); W6 = [np.r_[unit(ev)*j['force'], unit(ev)*j['torque']] for _ in times]; now = [None]; mj_step = mj.mj_step
    def adv(dur):
        if now[0] is None: return L_adv(dur)
        m0 = L.op; tgt = now[0]; fr = d.xfrc_applied
        def step(mm, dd): dd.xfrc_applied[L.cb] = tgt; mj_step(mm, dd)
        mj.mj_step = step
        try: L_adv(dur)
        finally: mj.mj_step = mj_step
    L_adv = L.adv; L.adv = adv
    def meas():
        mj.mj_forward(m, d); wp = np.stack([p7(iW@x) for x in p.poses(p.wrist_ids)]); tw = np.zeros((2, 6)); v = np.zeros(6)
        for s, bd in enumerate(p.wrist_ids): mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_XBODY, bd, v, 0); tw[s] = np.r_[iW[:3, :3]@v[3:], iW[:3, :3]@v[:3]]
        mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_XBODY, L.cb, v, 0); T = iW@L.cube()
        put = lambda T: (env.batch.reset(mask, t32(np.clip(p.hand_q(), lim[:, 0]+1e-6, lim[:, 1]-1e-6)), t32(d.qvel[hdof]), t32(wp), t32(tw), t32(p7(T)), t32(np.r_[iW[:3, :3]@v[3:], iW[:3, :3]@v[:3]])), env.batch.state())[1]
        true = put(T); return true, true  # the perception model adds the tracker's errors to its own copy
    true, st = meas(); env._state = st; env.progress = reset_progress(torch.zeros(1, dtype=torch.long)); env.history = reset_history(st); env.perception_state = env.perception.reset(None, mask, torch.full((1,), 1+j['seed'], dtype=torch.long), st); obs = env._observation(); pend = t32(q[0]); E = []; nd = len(L.dg); room = []; gap = []; bad = 0; why = 'end'; TE = []
    with torch.inference_mode():
        for k in range(n+START_HOLD):
            act = actor.simulation_action(obs); goal = env._goal(next_goal_index(env.progress, env.num_states), held(env.progress)); dec = decode_action(act, goal, env.history, env.lower, env.upper, env.config.action, progress=env.progress)
            if bool(dec.command_infeasible[0]): why = 'command'; break
            ch = dec.issued.finger_q-pend; pend = project_abd(pend+(2/3)*torch.where(ch.abs() < .02, 0., ch), (.31, .2)); iw = dec.issued.wrist_pose[0].numpy().astype(float); X = [W@mat(iw[s]) for s in range(2)]; fc = pend[0].numpy().astype(float)
            now[0] = next((x for t, x in zip(times, W6) if t <= k < t+15), None) if j['force'] or j['torque'] else None
            if j['hit'] and k in times: d.qvel[L.cv:L.cv+3] += unit(ev)*j['hit']; d.qvel[L.cv+3:L.cv+6] += unit(ev)*j['hit']*20
            for _ in range(5): L.tick(X, fc)
            true, st = meas(); env._state = st; tr = advance(env.progress, true, goal, None, n, dropped=torch.zeros(1, dtype=torch.bool), raw_action=act, num_states=env.num_states, config=env.config.termination); pe, re, _, _ = object_errors(true, goal); E.append((float(pe[0])*1000, float(re[0])*180/np.pi))
            env.progress = tr.progress; env.history = commit_history(env.history, dec); env.perception_state = env.perception.advance(env.perception_state, st, env.progress.steps, dec.issued.finger_q); obs = env._observation(); (k % 2 == 1) and snap(3); gap.append(float(np.abs(fc-p.hand_q()).max())); TE.append([err(x, y) for x, y in zip(p.poses(p.wrist_ids), X)])
            aq = p.arm_q(); room.append(np.degrees(np.minimum(aq-np.tile(L.lo, 2) if len(L.lo) == 7 else aq-L.lo, (np.tile(L.hi, 2) if len(L.hi) == 7 else L.hi)-aq))); bad = bad+1 if E[-1][0] > 100 or E[-1][1] > 90 else 0
            if bad >= 10: why = 'lost'; break
            if bool(tr.reference_end[0]): break
    E, room, dg, TE = np.array(E), np.array(room), np.stack(L.dg[nd:]), np.array(TE); F = rp.DIAG; np.savez_compressed(out/'lab.npz', qpos=np.array(log, np.float32), phase=ph, W=W, E=E, gap=gap, events=times)
    return dict(j, settled=[round(x, 1) for x in settled], result=why, complete=why == 'end', ran_s=round(len(E)/50, 1), of_s=round((n+START_HOLD)/50, 1), pos_med=round(float(np.median(E[:, 0])), 1), rot_med=round(float(np.median(E[:, 1])), 1), pos_p95=round(float(np.percentile(E[:, 0], 95)), 1), rot_p95=round(float(np.percentile(E[:, 1], 95)), 1), rot_max=round(float(E[:, 1].max()), 1), end=[round(float(x), 1) for x in E[-25:].mean(0)], good=round(float(np.mean((E[:, 0] < 10) & (E[:, 1] < 15))), 2),
        accepted=dg[:, :, F.index('accepted')].mean(0).round(3).tolist(), wrist_mm_p95=np.percentile(TE[:, :, 0], 95, axis=0).round(1).tolist(), room=[round(float(room[:, :7].min()), 1), round(float(room[:, 7:].min()), 1)], gap_max=round(max(gap), 2), gap_p99=round(float(np.percentile(gap, 99)), 2), over35=int(np.sum(np.array(gap) > .35)), stop=L.stop, contacts=L.bad)
def job(j):
    torch.set_num_threads(1); t = time.time()
    try: return dict(lab(j), wall=round(time.time()-t))
    except Exception:
        import traceback; return dict(j, error=traceback.format_exc()[-900:])
S = {}
if __name__ == '__main__':
    actor, meta = load_v1g_actor(Path(sys.argv[1])); out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True); S.update(out=out, actor=actor.cpu().eval(), action=action_scales_for_saved_contract(meta['physical_identity']['action']), scene=open_cube1_scene(Path(os.environ['LIBRARY']), os.environ['CLIP'], None, Path(os.environ['Q'])))
    J = [dict(dict(mm=5, deg=5, seed=0, acc=2, mu=.4, cam=0, force=0, torque=0, hit=0), **j) for j in json.loads(sys.argv[4])]; t = time.time(); R = []
    with mp.get_context('fork').Pool(int(sys.argv[3])) as pool:
        for r in pool.imap_unordered(job, J): R.append(r); json.dump(R, open(out/f'{os.environ.get("PART", "cases")}.json', 'w')); print(json.dumps({k: v for k, v in r.items() if k not in ('acc', 'accepted', 'contacts')}) if 'error' not in r else r['error'], flush=True)
    print(sum(r.get('complete', False) for r in R), '/', len(R), round(time.time()-t), 's')
