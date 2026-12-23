"""Where may the whole task stand in front of the robot? Real controller core (joint limits, coupled J6/J7, elbow search, speed cap) follows recorded policy commands, arms = delay + lag, no physics.
place.py BUNDLE.npz CMDS(comma list of path.npy) WORKERS 'JSON list of [yaw, dx, dy, dz]' [vel]"""
import sys, os, json, time, numpy as np
sys.path.insert(0, os.environ['LAB_CAND_DIR']); from lab_cand import *; import multiprocessing as mp
FIT = np.array([.008]*4+[.018]*3+[.008]*4+[.027]*3); S = {}
def load_export():
    import importlib.util as iu
    x = iu.spec_from_file_location('export_bag', rp.TELEOP/'test/replay/export_bag.py'); m = iu.module_from_spec(x); x.loader.exec_module(m); return m
def lab():
    if 'L' not in S:
        keep = rp.field_profile
        def profile(out, overlays, base=keep):
            r = base(out, overlays); v = VEL; r.update({'arm.analytic_sdk_velocity_ratio': v, 'arm.max_command_rate_rad_sec': np.radians(1.8*v*.9)}); out.write_text(load_export().configuration(r)); return r
        rp.field_profile = profile; S['L'] = Lab(Path(f'/DATA/dexgym/wristobs/tmp/place/{os.getpid()}'))
    return S['L']
def coupled(q): q = np.degrees(q); return np.stack([110.5-1.025*np.abs(q[..., 7*s+5])-np.abs(q[..., 7*s+6]) for s in range(2)], -1)
def one(a):
    x, f = a; yaw, off = x[0], x[1:]; L = lab(); L.start(); p = L.p; z = S['z']; w = z['wrist_ref']; A = rp.DIAG.index('accepted')
    W = L.world(w[0], yaw, off); C = np.load(f)[:, 1:15].reshape(-1, 2, 7); T0 = [W@mat(w[0, s]) for s in range(2)]; hR = [Rot.from_matrix(L.hw[s][:3, :3]) for s in range(2)]
    delay = np.array(p.delay)+FIT; q = np.array(p.home_arm, float); hist = [q.copy()]; al = np.where(p.filt > 0, 1-np.exp(-TICK/np.maximum(p.filt, 1e-12)), 1.); nd = np.round(delay/TICK).astype(int); fp = fR = None; Q, N, G, D = [], [], [], []
    def tick(X):
        nonlocal fp, fR, q
        P = np.stack([m[:3, 3] for m in X]); R = [m[:3, :3] for m in X]
        if fp is None: fp, fR = P.copy(), list(R)
        else:
            fp = fp+L.ap*(P-fp)
            for s in range(2): fR[s] = Slerp([0, 1], Rot.from_matrix(np.stack([fR[s], R[s]])))(L.ar).as_matrix()
        tcp = np.stack([(inv(L.Wb[s])@tf(fp[s], fR[s])@L.w2t[s])[:3] for s in range(2)]); cmd, dg, stop = L.br.step(q, tcp, TICK); hist.append(np.array(cmd)); q0 = q
        des = np.array([hist[max(len(hist)-1-n, 0)][j] for j, n in enumerate(nd)]); q = q+al*(des-q); Q.append(hist[-1]); N.append(dg[:, A].copy()); D.append(np.abs(hist[-1]-q0).max()); return stop
    for k in range(1375):
        u = rp.min_jerk(min(1., (k+1)/1000)); tick([tf((1-u)*L.hw[s][:3, 3]+u*T0[s][:3, 3], Slerp([0, 1], Rot.concatenate([hR[s], Rot.from_matrix(T0[s][:3, :3])]))(u).as_matrix()) for s in range(2)])
    pre = len(Q); q_start = q.copy()
    for c in C:
        X = [W@mat(c[s]) for s in range(2)]
        for _ in range(5): tick(X)
    Q, N, D = np.array(Q), np.array(N), np.array(D); lo, hi = np.tile(L.lo, 2) if len(L.lo) == 7 else L.lo, np.tile(L.hi, 2) if len(L.hi) == 7 else L.hi
    room = np.degrees(np.minimum(Q-lo, hi-Q)); no = np.flatnonzero((N[pre:] < .5).any(1)); cp = coupled(Q[pre:])
    return dict(x=x, cmd=os.path.basename(os.path.dirname(f)), refused_prep=int((N[:pre] < .5).any(1).sum()), refused=len(no), first_s=round(float(no[0]*TICK), 2) if len(no) else None, coupled=cp.min(0).round(1).tolist(), at_s=(cp.argmin(0)*TICK).round(1).tolist(), room=round(float(room[pre:].min()), 1), room_joint=int(room[pre:].min(0).argmin())+1, lead=round(float(D[pre:].max()), 3), start=np.degrees(q_start).round(0).astype(int).tolist())
if __name__ == '__main__':
    S['z'] = dict(np.load(sys.argv[1], allow_pickle=False)); X = json.loads(sys.argv[4]); VEL = int(sys.argv[5]) if len(sys.argv) > 5 else 30; t = time.time()
    with mp.get_context('fork').Pool(int(sys.argv[3])) as pool:
        for r in pool.imap_unordered(one, [(x, f) for x in X for f in sys.argv[2].split(',')]): print(json.dumps(r), flush=True)
    print('done', round(time.time()-t, 1), 's')
