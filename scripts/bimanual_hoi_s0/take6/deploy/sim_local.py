"""The two-arm simulation of ../twoarm.sh on the workstation, with the robot's own way to the start and a person who lets go.

The simulation is ../../cube1_wristobs/deploy/check_sim.py as it is, with small replacements in memory: this folder's pose_core.py instead of the shared one, no step-by-step comparison
with the training code (its libraries are on the training machine; the comparison was done there), and three more case fields:
  path "platform"  Home to the start as the platform does it (executor.Approach: straight line, slow), its refusals, room, contacts and lag in `way`
  wait s           after closing, the person lets go and nothing happens for that long: the left hand alone holds the block, nobody corrects anything
  early s          the person lets go that long before the fingers have finished closing (default: 0.5 s after)
usage: sim_local.sh BUNDLE.npz OUT_DIR WORKERS CASES.json
"""
import json, os, shutil, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent; SHARED = HERE.parents[1]/'cube1_wristobs/deploy'


def build(folder):
    """A copy of the shared simulation with the replacements."""
    folder.mkdir(parents=True, exist_ok=True); s = (SHARED/'check_sim.py').read_text()
    for f in ('hbias.json', 'camera_example.json', 'hfric.json'):
        if (SHARED/f).is_file(): shutil.copy(SHARED/f, folder/f)
    shutil.copy(HERE/'pose_core.py', folder/'pose_core.py')
    def rep(a, b, n=1):
        nonlocal s
        assert s.count(a) == n, (s.count(a), a[:90]); s = s.replace(a, b)
    s = '\n'.join(x for x in s.split('\n') if not x.startswith('from dexgym.'))
    rep("tr = Training(S['actor'], S['action'], model, ref); ", '')
    i = s.index("obs, act, cmd = tr.step("); j = s.index("dw = cmd[:14]", i); s = s[:i]+"obs, act, cmd = r['obs'], r['action'], r['cmd']; "+s[j:]
    rep("    for k in range(1375):\n        u = rp.min_jerk", """    way = None
    if j.get('path') == 'platform':
        sys.path[:0] = [str(Path.home()/'teleop_ws/tools/sim2real'), str(Path.home()/'teleop_ws/tools/cube1_observe')]; sys.dont_write_bytecode = True; from executor import Approach
        goal = dict(wrist=np.stack([C.pose7(x) for x in T0]), q=wide); A = Approach(dict(arm=p.arm_q(), q=p.hand_q(), wrist=np.stack([C.pose7(x) for x in L.hw])), goal, types.SimpleNamespace(home=p.home_arm, lead=100, settle=25), limits=Approach.REAL_LIMITS)
        lead.clear(); arms.clear(); L.bad = {}; done = False; low = 9.; stood = 0; handg = [g for g in range(p.m.ngeom) if (mujoco.mj_id2name(p.m, mujoco.mjtObj.mjOBJ_GEOM, g) or '').startswith(('l_', 'r_')) and p.m.geom_contype[g]]
        while not done or stood < 100:
            if not done: X7, fq, done = A.next()
            else: stood += 1   # 2 s of standing still at the start
            d.qpos[L.cq:L.cq+7] = (0, 2, .5, 1, 0, 0, 0); d.qvel[L.cv:L.cv+6] = 0
            for _ in range(5): tick0([W0 for W0 in (mat(x) for x in X7)], fq)
            L.odd(); low = min(low, float(d.geom_xpos[handg, 2].min())-.74)
        AR = np.array(arms); rm = np.degrees(np.minimum(AR[:, :14]-np.resize(L.lo, 14), np.resize(L.hi, 14)-AR[:, :14])).min(0); g2 = np.degrees(AR[:, :14]).reshape(-1, 2, 7); H0 = np.degrees(np.array(lead)); gone = [err(b, T0[s]) for s, b in enumerate(p.poses(p.wrist_ids))]
        way = dict(seconds=round(A.k/50, 1), refused=int((np.stack(L.dg)[:, :, ACC] < .5).any(1).sum()), room_deg=rm.round(1).tolist(), pair_deg=(110.5-1.025*np.abs(g2[..., 5])-np.abs(g2[..., 6])).min(0).round(1).tolist(), lead_deg=round(float(H0.max()), 2), contacts=dict(L.bad), hand_over_desk_cm=round(100*low, 1), arrived=[[round(float(v), 2) for v in x] for x in gone], move_mm=[round(1000*float(np.linalg.norm(L.hw[s][:3, 3]-T0[s][:3, 3]))) for s in range(2)], start_deg=np.degrees(AR[-1, :14]).round(1).tolist())
        L.bad = {}
        if j.get('until') == 0: return dict(j, result='way', way=way)
    for k in range(0 if way else 1375):
        u = rp.min_jerk""")
    rep("    if not j.get('kept'): L.op = None        # kept 1: a person keeps the block in place until the policy starts\n    for k in range(375): u1 = min(1., k/250) if j.get('open') else 1.; tick(T0, (1-u1)*wide+u1*q0[0])\n    L.op = None\n", """    if not j.get('kept'): L.op = None
    free = 375 if j.get('early') is None else 250-int(round(j['early']/TICK))   # when the person lets go
    for k in range(375):
        u1 = min(1., k/250) if j.get('open') else 1.
        if k == free: L.op = None
        tick(T0, (1-u1)*wide+u1*q0[0])
    L.op = None; was = L.cube(); slid = []
    for k in range(int(round((j.get('wait') or 0)/TICK))):   # the left hand alone, closed, nobody and nothing corrects
        tick(T0, q0[0])
        if k % 25 == 0: slid.append(err(L.cube(), was))
    held_alone = dict(mm=round(slid[-1][0], 1), deg=round(slid[-1][1], 1), worst=[round(max(x[i] for x in slid), 1) for i in range(2)]) if slid else None
    why0 = core.cube.check(ns(L.t), 200)
    if why0 or core.cube.error()['mm'] > 40 or core.cube.error()['deg'] > 40: return dict(j, result='no start', complete=False, way=way, alone=held_alone, blocker=why0, shown=[round(core.cube.error()[x], 1) for x in ('mm', 'deg')] if core.cube.error() else None)   # what the page would refuse
""")
    rep("    return dict(j, result=why,", "    return dict(j, way=way, alone=held_alone, result=why,")
    i = s.index("    actor, meta = load_v1g_actor("); k = s.index("    J = [dict(dict(mm=5", i)
    s = s[:i]+"    out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True); S.update(hbias=json.loads(Path(__file__).with_name('hbias.json').read_text()), out=out, bundle=sys.argv[2], scene=(None,)*4, cal=json.loads(Path(__file__).with_name('camera_example.json').read_text()))\n"+s[k:]
    (folder/'check_sim.py').write_text(s)


if __name__ == '__main__':
    bundle, out, workers, cases = sys.argv[1:]; os.makedirs(out, exist_ok=True); folder = Path(out)/'build'; build(folder); __file__ = str(HERE.parent/'twoarm.py'); t = Path(__file__).read_text(); a = 'deploy = Path(__file__).resolve().parents[1] / "cube1_wristobs/deploy"'
    assert t.count(a) == 1; sys.argv = ['twoarm.py', 'check_sim', '-', bundle, out, workers, cases]; exec(compile(t.replace(a, f'deploy = Path({str(folder.resolve())!r})'), __file__, 'exec'))
