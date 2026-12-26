"""handfit.py TAG...: which simulated hand gives the robot's first turn for THREE policies at once (39000: turns; 41000 (x) and 42000: block carried along).
Robot: turn error of the block 2.4 to 4.4 s, all runs of a policy; simulation: croll2 groups named 'HAND | POLICY'. Also the share still going at 5 s."""
import sys, json, numpy as np; from pathlib import Path; from multiprocessing import Pool; from scipy.spatial.transform import Rotation as Rot
W = "/DATA/dexgym/wristobs/tmp/"; sys.path.insert(0, W+"m2/home/dexgym/tools/pose_policy"); import pose_core as C
cal = json.loads(Path(W+"flip/runs/cal.json").read_text()); b = C.Bundle(Path("/DATA/dexgym/wristobs/code/artifacts/cube_new1/deploy/new1_v_42000_low.npz")); g = C.Geometry(b, cal); ref = np.asarray(b.d["object_ref"]); IR = np.linalg.inv(np.stack([C.mat(p) for p in ref]))
sym = [np.block([[np.asarray(s)[:3, :3], np.zeros((3, 1))], [np.zeros((1, 3)), 1]]) for s in C.box_rotations()]; KS = np.arange(0, 260, 5)
def robot(r):
    run = Path(W+"flip/runs/"+r); run = run if (run/"meta.json").exists() and (run/"stamps.npy").exists() else Path(W+"m2/runs/"+r); t0 = json.loads((run/"meta.json").read_text())["t0"]; P = np.load(run/"poses.npy"); P = P[P[:, 0] != 0]; T = P[:, 0]/1e9; st = (np.load(run/"stamps.npy")[:714, 0]-t0)/1e9
    x = [g.reference_camera@C.mat(p) for p in P[:, 2:]]; s = min(sym, key=lambda s: C.angle((IR[0]@x[8]@s)[:3, :3])); o = np.full(len(KS), np.nan)
    for i, k in enumerate(KS):
        if k < len(st) and st[k] > 0: o[i] = np.degrees(C.angle((IR[max(0, k-9)]@x[min(np.searchsorted(T, st[k]), len(x)-1)]@s)[:3, :3]))
    return o
RUNS = {'v42': "20261224T201827 20261224T201943 20261224T202123 20261224T202256 20261224T202530 20261224T202755", 'x41': "20261224T160922 20261224T161133",
        's39': "20261224T130614 20261224T130909 20261224T163822 20261224T164134 20261224T164342 20261224T164458 20261224T164723 20261224T172811 20261224T173151 20261224T175227 20261224T175429 20261224T175638"}
if __name__ == '__main__':
    with Pool(6) as p: R = {k: np.stack(p.map(robot, v.split())) for k, v in RUNS.items()}
    sel = [int(round(t*10)) for t in (2.4, 2.7, 3.0, 3.3, 3.6, 4.0, 4.4)]; f = lambda a: " ".join("%3.0f" % x for x in a)
    print("block turn error, deg, at 2.4 2.7 3.0 3.3 3.6 4.0 4.4 s"); RM = {k: np.nanmedian(v, 0) for k, v in R.items()}
    for k, v in R.items(): print("%-26s %s | %s  (%d runs)" % ("ROBOT", k, f(RM[k][sel]), len(v)))
    out = {}
    for tag in sys.argv[1:]:
        z = np.load(f"{W}m2/c/{tag}.npz", allow_pickle=True); m = int(z["m"]); X = z["rec"]; X = X if X.shape[0] == len(z["names"])*m else np.moveaxis(X, 1, 0)
        for i, n in enumerate(z["names"]):
            r = X[i*m:(i+1)*m]; h, p = str(n).split(" | "); out.setdefault(h, {})[p] = (np.median(np.linalg.norm(r[:, :, :3], axis=-1), 0), r[:, min(50, r.shape[1]-1), -1].mean())
    a = slice(24, 45); rows = []
    for h, d in out.items():
        e = {p: np.sqrt(np.nanmean((d[p][0][a]-RM[p][a])**2)) for p in RM if p in d}; rows.append((np.mean(list(e.values())), h, d, e))
    for s, h, d, e in sorted(rows, key=lambda x: x[0]): print("%-26s misfit %4.1f | " % (h, s)+" | ".join("%s %s (off %2.0f, on %3.0f%%)" % (p, f(d[p][0][sel]), e[p], 100*d[p][1]) for p in RM if p in d))
