"""One robot run -> what happened, where it left the simulation and the earlier runs, and (with --replay) which friction it looks like. Start it with after_run.sh, which keeps it off the robot's cores.

    after_run.sh [RUN]                     RUN: a folder in ~/.local/state/dex-sim2real/pose_runs, default the newest
    after_run.sh [RUN] --replay [N]        also sends the recorded commands to N (default 4) simulated robots at 1, 2 and 3 x friction on the training machine
    after_run.sh [RUN] --show              only fetches and compares a replay that already ran (lost connection)
    after_run.sh --pack RUN_ITER...        (re)builds the simulated reference of a policy, e.g. new1_v_41000, from its finished exam (after_run_pack.py)
Reads the records only. Reference of the simulation: the exam of the same policy; if there is none, of new1_s_39000.
"""
import argparse, json, os, re, subprocess, sys, time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot

HERE = Path(__file__).resolve().parent; POLICY = Path.home()/'dexgym/tools/pose_policy'; sys.path.insert(0, str(POLICY)); import pose_core as C
RUNS = Path.home()/'.local/state/dex-sim2real/pose_runs'; EVENTS = Path.home()/'.local/state/dex-sim2real/events.jsonl'; PROFILES = Path.home()/'hoi_ws/calibrations/d435_robot/profiles'
REF = HERE.parents[3]/'artifacts/cube_new1/run_ref'; HOST = 'root@172.16.130.162'; FAR = '/DATA/dexgym/wristobs'; BASE = 'new1_s_39000'; EARLIER = ('20261224T130614', '20261224T130909')
N = 714; HZ = 50; F5 = ('thumb', 'index', 'middle', 'ring', 'little'); JOINT = [f'{h} {f}{k}' for h in 'LR' for f in F5 for k in range(4)]
Z = np.load(POLICY/f'policies/{BASE}_low.npz'); W = Z['world_from_reference'].astype(float); WR, OR = Z['wrist_ref'].astype(float), Z['object_ref'].astype(float); GOAL = np.clip(np.arange(N)-9, 0, len(OR)-1)


def sh(cmd, **k): return subprocess.run(cmd, check=True, text=True, **k)
def ssh(cmd, **k): return sh(['ssh', '-o', 'ConnectTimeout=8', HOST, cmd], **k)
def turned(q):
    """(T,4) or (R,T,4): angle turned about the block's long axis since the start, deg; NaN stays NaN."""
    ok = np.isfinite(q[..., 0]); m = Rot.from_quat(np.where(ok[..., None], q, [0, 0, 0, 1.]).reshape(-1, 4)); a = q.reshape(-1, 4).shape[0]
    d = np.zeros(a); d[1:] = (m[:-1].inv()*m[1:]).as_rotvec(degrees=True)[:, 2]; d = d.reshape(q.shape[:-1]); d[..., 0] = 0; return np.where(ok, np.cumsum(d, -1), np.nan)
def turn_ref(): return turned(OR[GOAL][:, 3:])


def track(c):
    """Block (…,T,7) in the reference frame, T from control 0 -> behind (deg about the long axis, reference minus block), error deg, mm, height of the left end against the reference mm."""
    T = c.shape[-2]; o = OR[GOAL[:T]]; ok = np.isfinite(c[..., 0]); q = np.where(ok[..., None], c[..., 3:], [0, 0, 0, 1.]); R = Rot.from_quat(q.reshape(-1, 4)); L = q.shape[:-1]
    G = Rot.from_quat(np.broadcast_to(o[:, 3:], L+(4,)).reshape(-1, 4)); A = R.as_matrix()[:, :, 2].reshape(L+(3,)); B = Rot.from_quat(o[:, 3:]).as_matrix()[:, :, 2]; ax = WR[GOAL[:T], 0, :3]-WR[GOAL[:T], 1, :3]
    end = lambda p, a: (p+np.sign((a*ax).sum(-1))[..., None]*.05*a)@W[:3, :3].T
    e = (G.inv()*R).as_rotvec(degrees=True).reshape(L+(3,))       # the start error about the long axis counts from the first control on
    out = dict(behind=turn_ref()[:T]-turned(c[..., 3:])-e[..., :1, 2], deg=np.linalg.norm(e, axis=-1), mm=1e3*np.linalg.norm(c[..., :3]-o[:, :3], axis=-1), left=1e3*(end(c[..., :3], A)-end(o[:, :3], B))[..., 2])
    return {k: np.where(ok, v, np.nan) for k, v in out.items()}


def wrists(cmd, wr):
    """(…,T,14) command and measured wrist -> how far behind the command (mm, deg) and against the reference (height mm, turn deg), each (…,T,2)."""
    T = wr.shape[-2]; s = wr.shape[:-1]; a, b = np.nan_to_num(cmd, nan=.5).reshape(s+(2, 7)), np.nan_to_num(wr, nan=.5).reshape(s+(2, 7)); r = np.broadcast_to(WR[GOAL[:T]], s+(2, 7))
    an = lambda p, q: np.degrees(2*np.arccos(np.clip(np.abs((C._unit(p[..., 3:])*C._unit(q[..., 3:])).sum(-1)), 0, 1))); bad = ~np.isfinite(wr[..., :1])
    return {k: np.where(bad, np.nan, v) for k, v in dict(lag_mm=1e3*np.linalg.norm(a[..., :3]-b[..., :3], axis=-1), lag_deg=an(a, b), up=1e3*((b-r)[..., :3]@W[:3, :3].T)[..., 2], tilt=an(b, r), up_cmd=1e3*((b-a)[..., :3]@W[:3, :3].T)[..., 2]).items()}


def robot(name):
    d = RUNS/name
    if not (d/'meta.json').exists(): raise SystemExit(f'{name}: no meta.json, a record this script cannot read')
    L = lambda k: np.load(d/(k+'.npy'), mmap_mode='r'); meta = json.loads((d/'meta.json').read_text()); info = np.array(L('info')); n = min(int((info[:, 0] > 0).sum()), N); said, last = why(name); n = min(n, last+1) if last >= 25 else n; info = info[:n]   # after the platform's last frame nothing was sent any more
    p = np.array(L('poses')); p = p[p[:, 0] != 0]; st = np.array(L('stamps'))[:n]; cal = json.loads((PROFILES/meta['calibration']/'calibration.json').read_text()); g = C.Geometry(C.Bundle(POLICY/f'policies/{BASE}_low.npz'), cal)
    if n < 25 or len(p) < 10: raise SystemExit(f'{name}: only {n} controls and {len(p)} poses recorded, nothing to compare')
    X = np.array([g.reference_camera@C.mat(x) for x in p[:, 2:]]); sym = [np.asarray(s)[:3, :3] for s in C.box_rotations()]; ref = C.mat(OR[0])[:3, :3]; S = min(sym, key=lambda s: C.angle(X[8, :3, :3]@s@ref.T)); flips = []
    for i in range(len(X)):                    # follow the block through its own symmetry: the same face stays the same face
        if i > 8:
            if C.angle(X[i, :3, :3]@S@X[i-1, :3, :3].T) > np.radians(40): b = min(sym, key=lambda s: C.angle(X[i, :3, :3]@s@X[i-1, :3, :3].T)); flips += [(p[i, 0]-(st[0, 0]-meta['t0']))/1e9] if b is not S else []; S = b
        X[i, :3, :3] = X[i, :3, :3]@S
    P7 = np.array([C.pose7(x) for x in X]); t0 = st[0, 0]-meta['t0']; at = lambda t: P7[np.clip(np.searchsorted(p[:, 0], t), 0, len(p)-1)]
    joints, cmd, wr = np.array(L('joints'))[:n], np.array(L('cmd'))[:n], np.array(L('wrist'))[:n].reshape(n, 14); pol = meta['policy']
    return dict(name=name, n=n, said=said, meta=meta, policy=f"{pol['run']}_{pol['iteration']}", cube=at(st[:, 0]-meta['t0']+2e7), after=at(np.array([st[-1, 0]-meta['t0']+9e8]))[0], seen_after=(p[-1, 0]-(st[-1, 0]-meta['t0']))/1e9, c=cmd[:, 14:], q=joints[:, 14:], wc=cmd[:, :14], w=wr,
                age=info[:, 2], held=info[:, 3], ms=info[:, 4], tick=np.diff(st[:, 0])/1e6, gap=np.diff(p[(p[:, 0] >= t0) & (p[:, 0] <= t0+n*2e7), 0])/1e6, late=(p[:, 1]-p[:, 0])/1e6, flips=flips)


def simulated(policy):
    out = {}
    for g in (1, 2, 3):
        f = REF/f'{policy}_x{g}.npz'
        if not f.exists(): continue
        z = {k: np.load(f)[k].astype(float) for k in ('hands', 'cube', 'err', 'path')}; e = z['err']; end = np.isfinite(e[:, -1, 0]); good = end & (np.median(e[:, -5:, 1], 1) <= 30) & (e[:, -5:, 0].max(1) < 60)
        out[g] = dict(z, good=good, runs=len(e), **track(z['cube']), w=wrists(z['path'][..., 1:15], z['path'][..., 15:29]))
    return out


def pack(names):
    REF.mkdir(parents=True, exist_ok=True); r = ssh('echo 1000 > /proc/self/oom_score_adj; OPENBLAS_NUM_THREADS=1 nice -n 19 /DATA/dexgym/venv/bin/python -W ignore - '+' '.join(names), input=(HERE/'after_run_pack.py').read_text(), capture_output=True); print(r.stdout.strip())
    have = re.findall(r'^(\S+ x\d): \d+ runs', r.stdout, re.M)
    if have: sh(['scp', '-q']+[f"{HOST}:{FAR}/tmp/after/ref/{h.replace(' ', '_')}.npz" for h in have]+[str(REF)])


def why(name):
    """The platform's own messages from the start of this run until its output ended."""
    t = time.strftime('%Y-%m-%dT%H:%M', time.strptime(name[:13], '%Y%m%dT%H%M')); s = time.mktime(time.strptime(name, '%Y%m%dT%H%M%S')); out = []; ses = None
    for l in EVENTS.read_text().splitlines()[-4000:]:
        if t[:10] not in l[:24]: continue
        e = json.loads(l); u = time.mktime(time.strptime(e['time'][:19], '%Y-%m-%dT%H:%M:%S'))
        if ses is None and e['phase'] == 'running' and abs(u-s) < 6: ses = e['session']
        if ses and e['session'] == ses and u >= s-6: out.append((e['frame'], f"{u-s:+.0f} s {e['message']} (frame {e['frame']})"))
    return [t for _, t in out[:6]], max([f for f, _ in out], default=0)


def first(x, lo, hi, tol, hold=10, start=75):
    """First control after 1.5 s from which x stays outside [lo - tol, hi + tol] for 0.2 s."""
    m = min(len(x), len(lo)); o = (x[:m] > hi[:m]+tol) | (x[:m] < lo[:m]-tol); r = 0
    for k in range(start, m):
        r = r+1 if o[k] else 0
        if r == hold: return k-hold+1
    return None


def lags(cmd, y):
    """(T,D) command and answer -> delay in ms that fits best, offset removed."""
    t = np.arange(len(cmd))*20.; best = []
    for L in range(0, 241, 5): x = np.stack([np.interp(t-L, t, cmd[:, k]) for k in range(cmd.shape[1])], 1); e = (y-x)[15:]; best.append(((e-e.mean(0))**2).mean())
    return 5*int(np.argmin(best))


def report(name):
    r = robot(name); have = simulated(r['policy']); src = r['policy']
    if not have:
        print(f"no simulated reference of {src} yet, packing"); pack([src]); have = simulated(src)
    if not have: src = BASE; have = simulated(src)
    n = r['n']; x = track(r['cube']); w = wrists(r['wc'], r['w']); old = {k: robot(k) for k in EARLIER if k != name}; ox = {k: track(v['cube']) for k, v in old.items()}; ow = {k: wrists(v['wc'], v['w']) for k, v in old.items()}
    # 1 verdict
    e_end = float(np.median(x['deg'][-5:])); mm = float(x['mm'][-5:].max()); done = n >= N; a = track(np.repeat(r['after'][None], N, 0)); a_mm = float(np.linalg.norm(1e3*(r['after'][:3]-OR[GOAL[n-1], :3]))); a_deg = float(np.degrees((Rot.from_quat(OR[GOAL[n-1], 3:]).inv()*Rot.from_quat(r['after'][3:])).magnitude()))
    drop = next((k for k in range(n) if x['mm'][k] > 60 and (x['mm'][k:k+10] > 60).all()), None); ok = done and mm < 60 and e_end <= 30
    print(f"=== {name}  {r['policy']}  (simulation: {', '.join(f'x{g} {h['runs']} runs, {int(h['good'].sum())} good' for g, h in have.items())}{'' if src == r['policy'] else ' of '+src})")
    print(f"1. {'SUCCESS' if ok else 'NOT a success'}: ran {n/HZ:.1f} of {N/HZ:.1f} s; block {'dropped at %.1f s' % (drop/HZ) if drop is not None else 'not dropped'}; at the end {e_end:.0f} deg and {mm:.0f} mm off the reference (limit 30 deg, 60 mm); {min(.9, r['seen_after']):.1f} s later {a_deg:.0f} deg, {a_mm:.0f} mm")
    for m in r['said']: print('   ', m)
    # 2 table
    allv = {k: np.concatenate([h[k][h['good']] if h['good'].sum() > 4 else h[k] for h in have.values()]) for k in ('behind', 'deg', 'mm', 'left')}; R = {k: np.nanpercentile(v, [5, 95], 0) for k, v in allv.items()}; tol = dict(behind=3, deg=3, mm=3, left=3); tr = turn_ref()
    print(f"2. against the 5-95 % range of the good simulated runs, * outside; then the earlier runs {', '.join(k[9:13] for k in old)}\n    t  | turned, reference | behind deg            | error deg             | off mm                | left end mm")
    for k in list(range(25, n, 25))+[n-1]:
        s = f'{(k+1)/HZ:5.1f} | {tr[k]-x["behind"][k]:5.0f} {tr[k]:5.0f}       '
        for q in ('behind', 'deg', 'mm', 'left'):
            v = x[q][k]; lo, hi = R[q][:, k]; s += f"| {v:4.0f}{'*' if v > hi+tol[q] or v < lo-tol[q] else ' '}[{lo:.0f},{hi:.0f}] {'/'.join('%.0f' % ox[o][q][k] if k < len(ox[o][q]) else '-' for o in old)}".ljust(24)
        print(s)
    say = []
    for q, u in (('behind', 'turn'), ('deg', 'rotation error'), ('mm', 'position'), ('left', 'left end')):
        k = first(x[q], *R[q], 5); O = np.stack([np.pad(ox[o][q], (0, N-len(ox[o][q])), constant_values=np.nan) for o in old]); lo, hi = np.nanmin(O, 0), np.nanmax(O, 0); lo, hi = np.where(np.isfinite(lo), lo, -1e9), np.where(np.isfinite(hi), hi, 1e9); j = first(x[q], lo, hi, 12 if q in ('behind', 'deg') else 10)
        better = '' if j is None else ' (%s)' % ('better' if np.nanmean(np.abs(x[q][j:j+25])) < np.nanmean(np.abs(O[:, j:j+25])) else 'worse')
        say.append(f"{u}: {'stays in the simulated range' if k is None else 'leaves the simulated range at %.1f s' % ((k+1)/HZ)}, {'like the earlier runs' if j is None else 'differs from the earlier runs from %.1f s%s' % ((j+1)/HZ, better)}")
    print('   '+'\n   '.join(say))
    sp = tr[:n]-x['behind']; stall = [k for k in range(50, n-40) if abs(tr[k+40]-tr[k]) > 25 and (sp[k:k+41]-sp[k]).__mul__(np.sign(tr[k+40]-tr[k])).max() < .25*abs(tr[k+40]-tr[k])]
    print('   '+(f"the block stands still while the reference turns on: from {stall[0]/HZ:.1f} s, at {sp[stall[0]]:.0f} deg of {tr[N-1]:.0f}" if stall else 'the block never stands still for 0.8 s while the reference turns on'))
    # 3 weak spot
    print('3. weak spot 7.7-8.6 s          this run | earlier '+' '.join(k[9:13] for k in old)+' | simulation '+', '.join(f'x{g} median [5,95]' for g in have))
    J = (1, 12, 14, 16, 18); rows = [('left end lowest 8.2-8.5 s, mm', lambda x, w, c, q: np.min(x['left'][..., 410:426], -1)), ('left wrist lifted 7.8-8.1 s, mm', lambda x, w, c, q: w['up'][..., 390:406, 0].max(-1)), ('left wrist tilted 7.8-8.1 s, deg', lambda x, w, c, q: w['tilt'][..., 390:406, 0].max(-1)),
         ('left wrist behind command, mm', lambda x, w, c, q: w['lag_mm'][..., 385:430, 0].mean(-1)), ('left wrist behind command, deg', lambda x, w, c, q: w['lag_deg'][..., 385:430, 0].mean(-1))]+[(f'load {JOINT[j]} 7.7-7.9 s, deg', lambda x, w, c, q, j=j: np.degrees(c[..., 385:395, j]-q[..., 385:395, j]).mean(-1)) for j in J]
    for u, f in rows:
        g_ = lambda v, xx, ww: '%5.1f' % f(xx, ww, v['c'], v['q']) if v['n'] >= 430 else '   - '; s = f'   {u:36s}{g_(r, x, w)} | {" ".join(g_(old[o], ox[o], ow[o]) for o in old)} |'
        for h in have.values(): v = f(h, h['w'], h['hands'][..., :40], h['hands'][..., 40:]); v = v[np.isfinite(v)]; s += ' %5.1f [%.0f,%.0f] ' % (np.median(v), *np.percentile(v, [5, 95])) if len(v) else ' - '
        print(s)
    # 4 fingers, wrists, timing
    g = 2 if 2 in have else list(have)[0]; h = have[g]; sc, sq = np.degrees(h['hands'][..., :40]), np.degrees(h['hands'][..., 40:]); c, q = np.degrees(r['c']), np.degrees(r['q']); print(f'4. outside the simulated 5-95 % range (x{g}), worst first; load = command minus angle, deg')
    for a_, b in ((25, 150), (150, 250), (250, 350), (350, 400), (400, 450), (450, 525), (525, 600), (600, 714)):
        b = min(b, n)
        if b-a_ < 15: break
        o = []
        for j in range(40):
            for lab, s, v in (('angle', sq, q), ('load', sc-sq, c-q)):
                m = s[:, a_:b, j].mean(1); m = m[np.isfinite(m)]
                if len(m) < 6: continue
                lo, md, hi = np.percentile(m, [5, 50, 95]); y = v[a_:b, j].mean(); d = max(y-hi, lo-y)
                if d > 1: o.append((d/(hi-lo+2), f'{JOINT[j]} {lab} {y:.0f} [{lo:.0f},{hi:.0f}]'))
        for s_ in (0, 1):
            for lab, k in (('mm behind', 'lag_mm'), ('deg behind', 'lag_deg')):
                m = h['w'][k][:, a_:b, s_].mean(1); m = m[np.isfinite(m)]; y = w[k][a_:b, s_].mean()
                if len(m) > 5 and y > np.percentile(m, 95)+.5: o.append(((y-np.percentile(m, 95))/(np.ptp(np.percentile(m, [5, 95]))+2), f"{'LR'[s_]} wrist {lab} {y:.1f} [{np.percentile(m, 5):.1f},{np.percentile(m, 95):.1f}]"))
        print(f'   {a_/HZ:.1f}-{b/HZ:.1f} s, {len(o)}: '+'; '.join(t for _, t in sorted(o, reverse=True)[:5]))
    mv = lambda c: [j for j in range(40) if np.ptp(np.convolve(c[:, j], np.ones(5)/5, 'valid')) > np.radians(8)]
    def answer(c, q, wc, w_): f = [lags(c[:, [j]], q[:, [j]]) for j in mv(c)]; return np.median(f), lags(wc[:, :3], w_[:, :3]), lags(wc[:, 7:10], w_[:, 7:10])
    ns = min(n, 600); mine = answer(r['c'][:ns], r['q'][:ns], r['wc'][:ns], r['w'][:ns]); full = np.flatnonzero(np.isfinite(h['cube'][:, ns-1, 0]))[:6]; them = [answer(h['hands'][i, :ns, :40], h['hands'][i, :ns, 40:], h['path'][i, :ns, 1:15], h['path'][i, :ns, 15:29]) for i in full]
    print('   delay fingers / left wrist / right wrist: %d / %d / %d ms' % mine+(', simulation %d / %d / %d ms' % tuple(np.median(them, 0)) if them else ''))
    print(f"   pose age ms median {np.median(r['age']):.0f}, 95 % {np.percentile(r['age'], 95):.0f}, max {r['age'].max():.0f}; gaps between poses over 40 ms: {int((r['gap'] > 40).sum())}, longest {r['gap'].max():.0f} ms; block held from memory in {int((r['held'] > 0).sum())} ticks; ticks later than 30 ms: {int((r['tick'] > 30).sum())}, longest {r['tick'].max():.0f} ms; compute 99 % {np.percentile(r['ms'], 99):.1f} ms"+(f"; the localizer changed the face at {[round(t, 1) for t in r['flips']]} s (followed)" if r['flips'] else ''))
    return r


FAR_CASES = '''import json,os,subprocess,sys,numpy as np
H,name,run,it,rob,until=sys.argv[1:4]+[int(v) for v in sys.argv[4:]]; D='scripts/bimanual_hoi_s0/cube1_wristobs/deploy/'; sys.path.insert(0,D); M=json.load(open(D+'measured_hand.json')); S=json.load(open(H+'starts.json'))[name]; cor=json.load(open(H+'correction.json'))
os.environ.update(ARM_ADD='0.6,4.2,-0.2,-1.6,-0.3,-1.5',LITTLE='0.06,15'); import gap_draw as g; J=[]; kv=[float(x) for x in open(D+'finger_kv.txt').read().split(',')]; fr=[round(max(x,.6)*1.35,2) for x in M['friction_deg']]
for i in range(rob):
    for k in (1,2,3): os.environ['GRIP']=str(k); J.append(dict(g.robot(np.random.default_rng([77,i]),False),skin=[.1,3],hkv=kv,hfric=fr,noise=0,cal_mm=0,cal_deg=0,vel=30,slow='fit',bundle=f'artifacts/cube_new1/deploy/{run}_{it}_low.npz',**({'correct':cor} if cor else {}),until=until,name=f'x{k}_{i}',seed=900+i,start=S,replay=H+name+'.npy'))
print(json.dumps(J))
'''


# a file of its own, not a command line: every test waits while a command line with the name of the simulation's script exists
FAR_GO = '''# go.sh FOLDER RUN POLICY_RUN ITER ROBOTS UNTIL JOBS TAG: replay of a robot run, written by after_run.py
echo 1000 > /proc/self/oom_score_adj; cd /DATA/dexgym/wristobs/code; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJ=new1; S=scripts/bimanual_hoi_s0/cube1_wristobs; B=artifacts/cube_new1/deploy/$3_$4_low.npz
C=$(/DATA/dexgym/venv/bin/python -W ignore $1/cases.py $1/ $2 $3 $4 $5 $6) || exit 1
exec 9>/DATA/dexgym/wristobs/tmp/sim.lock; flock 9; while pgrep -f "check_si[m]" > /dev/null; do sleep 1; done
J=$7; [ $J -gt 0 ] || J=$(awk '/MemAvailable/{j=int(($2/1024-4500)/2600); print (j<2?2:(j>8?8:j))}' /proc/meminfo)
PART=stick CARD=1 bash $S/sim2sim/run.sh ../deploy/check_sim.py artifacts/cube_new1/runs/$3/checkpoint_$4.actor.pt $B artifacts/cube_new1/sim2sim/$8 $J "$C" > ../logs/$8.log 2>&1
'''


def replay(name, robots, jobs):
    """The commands of the run on simulated robots like those of the exam: whose block moves like the real one?"""
    r = robot(name); run, it = r['policy'].rsplit('_', 1); tmp = REF.parent/'run_replay'/name; tmp.mkdir(parents=True, exist_ok=True); H = f'{FAR}/tmp/after/{name}/'; tag = f'after_{name}'
    sh([sys.executable, '-B', str(HERE/'replay_inputs.py'), str(tmp), f"{name}={RUNS/name}:{POLICY/f'policies/{BASE}_low.npz'}"], stdout=subprocess.DEVNULL); cor = json.loads((POLICY/'pose_input.json').read_text()).get('correction') or {}
    (tmp/'correction.json').write_text(json.dumps({k: v for k, v in cor.items() if k != 'note'})); (tmp/'cases.py').write_text(FAR_CASES)
    (tmp/'go.sh').write_text(FAR_GO); ssh(f'mkdir -p {H}'); sh(['scp', '-q']+[str(tmp/f) for f in (f'{name}.npy', 'starts.json', 'correction.json', 'cases.py', 'go.sh')]+[f'{HOST}:{H}'])
    print('   replay: waiting for the simulation (one test at a time on the training machine)', flush=True); ssh(f"bash {H}go.sh {H} {name} {run} {it} {robots} {r['n']} {jobs} {tag}")
    show(name)


def show(name):
    """Fetches what the replay has written and compares; also after a lost connection (--show)."""
    r = robot(name); tmp = REF.parent/'run_replay'/name; tmp.mkdir(parents=True, exist_ok=True); tag = f'after_{name}'
    sh(['rsync', '-aq', '--delete', '--include=*/', '--include=hands.npz', '--exclude=*', f'{HOST}:{FAR}/code/artifacts/cube_new1/sim2sim/{tag}/', str(tmp/'sim')]); x = track(r['cube']); tr = turn_ref(); n = r['n']; T = [k for k in (150, 200, 250, 300, 350, 400, 425, 450, 500, 550, 600, 650, 713) if k < n]
    print('5. the recorded commands on simulated robots at 1, 2 and 3 x friction: turned deg at '+' '.join(f'{(k+1)/HZ:.0f}s' if (k+1) % 50 < 2 else f'{(k+1)/HZ:.1f}s' for k in T)); print('   robot        ', ' '.join('%4.0f' % (tr[k]-x['behind'][k]) for k in T), ' left end lowest 8.2-8.5 s %.0f mm' % (x['left'][410:426].min() if n > 425 else np.nan)); score = {}
    for g in (1, 2, 3):
        c = [np.load(f)['cube'].astype(float) for f in sorted((tmp/'sim').glob(f'x{g}_*/hands.npz'))]; s = [track(v) for v in c]; v = np.array([np.pad(tr[:len(t['behind'])]-t['behind'], (0, N-len(t['behind'])), constant_values=np.nan) for t in s]); l = [t['left'][410:426].min() for t in s if len(t['left']) > 425]
        if not s: print(f'   x{g} no result'); continue
        d = []
        for t in s: m = min(n, len(t['behind'])); d.append(np.sqrt(np.mean(np.minimum(np.abs(t['behind'][:m]-x['behind'][:m]), 60)**2)*m/n+60**2*(n-m)/n))          # a block lost earlier than the robot's counts 60 deg from there on
        score[g] = np.median(d); print(f'   sim x{g} {len(s)} runs', ' '.join('%4.0f' % np.nanmedian(v[:, k]) if np.isfinite(v[:, k]).any() else '   -' for k in T), f" left end {np.median(l):.0f} mm" if l else '', '| distance to the robot %.0f deg (each %s)' % (score[g], ' '.join('%.0f' % y for y in sorted(d))))
    if score: b = min(score, key=score.get); print(f'   most alike: x{b}'+('' if len(score) < 2 or sorted(score.values())[1]-score[b] > 3 else ', but not clearly'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('run', nargs='?'); p.add_argument('--replay', nargs='?', type=int, const=4, default=0, metavar='N'); p.add_argument('--jobs', type=int, default=0); p.add_argument('--show', action='store_true', help='only fetch and compare a replay that already ran'); p.add_argument('--pack', nargs='+', metavar='RUN_ITER'); a = p.parse_args(); t0 = time.time()
    if a.pack: pack(a.pack); sys.exit()
    name = Path(a.run).name if a.run else max(d.name for d in RUNS.iterdir() if (d/'meta.json').exists())
    if not a.show: report(name); print(f'   ({time.time()-t0:.0f} s)', flush=True)
    if a.show: show(name)
    if a.replay: replay(name, a.replay, a.jobs); print(f'   ({time.time()-t0:.0f} s)')
