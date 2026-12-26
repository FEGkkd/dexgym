"""take6's inference core against the one installed for the block task: the same recorded robot runs through both must give the same bits.

python3 test_core.py [runs]   (reads ~/dexgym/tools/pose_policy and ~/.local/state/dex-sim2real/pose_runs, writes nothing)
"""
import hashlib, importlib.util, json, sys
import os; [os.environ.setdefault(k, '1') for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')]     # five processes share the workstation with the platform
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; OLD = Path.home()/'dexgym/tools/pose_policy'; RUNS = Path.home()/'.local/state/dex-sim2real/pose_runs'; CAL = Path.home()/'hoi_ws/calibrations/d435_robot/profiles'


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def replay(C, bundle, cal, cfg, run, meta):
    """Feeds the recorded joints and cube poses to a Core at the recorded times. Returns commands, observations and stops."""
    core = C.Core(bundle, cal=cal, correction=cfg.get('correction'), frame=cfg['frame_id'], max_age_ms=cfg['max_age_ms']); load = lambda k: np.load(run/(k+'.npy'), mmap_mode='r')
    joints, stamps, poses, t0 = load('joints'), load('stamps'), load('poses'), meta['t0']; k = 0; out = []; started = False
    n = int((np.asarray(stamps[:, 0]) > 0).sum()); m = int((np.asarray(poses[:, 1]) > 0).sum())
    for i in range(n):
        now, *st, _ = (int(x) for x in stamps[i]); q = np.asarray(joints[i])
        for s in range(2): core.cube.joints(s, st[s], q[7*s:7*s+7])
        while k < m and t0+int(poses[k, 1]) <= now: core.cube.pose(t0+int(poses[k, 0]), np.asarray(poses[k, 2:]), cfg['frame_id'], t0+int(poses[k, 1])); k += 1
        if not started:
            if core.cube.check(now): continue
            core.reset(None if meta['fingers'] is None else meta['fingers']); started = True
        try: r = core.step(q[:14], q[14:], st[:2], st[2:], now); out.append(np.r_[r['cmd'], r['obs'], r['action'], r['cube_stamp']])
        except RuntimeError as e: out.append(str(e))
        if core.policy.step_n and core.policy.step_n >= core.total: break
    return out


def one(run):
    """None when the run cannot be replayed any more (policy or calibration gone), else (policy, controls, network checks)."""
    meta = json.loads((run/'meta.json').read_text()); path = {hashlib.sha256(p.read_bytes()).hexdigest(): p for p in (OLD/'policies').glob('*.npz')}.get(meta['policy_sha']); cal = CAL/meta['calibration']/'calibration.json'
    if path is None or not cal.is_file(): return None
    old, new = module(OLD/'pose_core.py', 'core_old'), module(HERE/'pose_core.py', 'core_new'); cal = json.loads(cal.read_text()); a, b = (replay(C, path, cal, meta['config'], run, meta) for C in (old, new)); assert len(a) == len(b), run.name
    for x, y in zip(a, b): assert type(x) is type(y) and (x == y if isinstance(x, str) else x.tobytes() == y.tobytes()), run.name
    # the network alone on the recorded observations: what the robot really got
    p = new.Policy(new.Bundle(path)); obs, act, info = (np.load(run/(k+'.npy'), mmap_mode='r') for k in ('obs', 'action', 'info')); worst = 0.; net = np.flatnonzero((np.asarray(info[:, 0]) > 0) & (np.asarray(info[:, 1]) == 0))[::25]
    for i in net: p.step_n = int(info[i, 0])-1; worst = max(worst, float(abs(p.act(np.asarray(obs[i]))-act[i]).max()))
    assert worst < 1e-4, (run.name, worst); return path.name, len(a), len(net)


def main():
    runs = sorted(p for p in RUNS.iterdir() if (p/'meta.json').is_file()); runs = runs[-int(sys.argv[1]):] if len(sys.argv) > 1 else runs
    with Pool(5) as pool: got = pool.map(one, runs, 1)
    done = [x for x in got if x]; assert done, '没有可回放的记录'
    print(json.dumps(dict(runs=len(done), skipped=len(got)-len(done), empty=sum(x[1] == 0 for x in done), controls=sum(x[1] for x in done), policies=sorted({x[0] for x in done}), network_checks=sum(x[2] for x in done)), ensure_ascii=False))


if __name__ == '__main__': main()
