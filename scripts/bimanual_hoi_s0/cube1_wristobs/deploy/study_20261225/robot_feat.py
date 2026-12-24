"""robot_feat.py: every robot run on the common ruler, same columns as croll3's rec (state every 5 controls):
0-2 block turn error (rotvec deg, block axes), 3-5 block position error mm (lab axes), 6-11 wrists minus reference mm (lab axes, as the arm believes), 12 still running, 13-52 finger command minus reading deg."""
import sys, json, numpy as np; from pathlib import Path; from multiprocessing import Pool; from scipy.spatial.transform import Rotation as Rot
W = "/DATA/dexgym/wristobs/tmp/"; sys.path.insert(0, W+"m2/home/dexgym/tools/pose_policy"); import pose_core as C
cal = json.loads(Path(W+"flip/runs/cal.json").read_text()); b = C.Bundle(Path("/DATA/dexgym/wristobs/code/artifacts/cube_new1/deploy/new1_v_42000_low.npz")); g = C.Geometry(b, cal); ref = np.asarray(b.d["object_ref"]); IR = np.linalg.inv(np.stack([C.mat(p) for p in ref])); Wm = np.asarray(b.d["world_from_reference"])[:3, :3]
sym = [np.block([[np.asarray(s)[:3, :3], np.zeros((3, 1))], [np.zeros((1, 3)), 1]]) for s in C.box_rotations()]; KS = np.arange(0, 714, 5)
WK = [k for k in b.d if 'wrist' in k and np.asarray(b.d[k]).ndim == 3 and len(b.d[k]) == len(ref)]; wref = np.asarray(b.d[WK[0]])
def robot(r):
    run = Path(W+"ruler/runs/"+r); meta = json.loads((run/"meta.json").read_text()); t0 = meta["t0"]; P = np.load(run/"poses.npy"); P = P[P[:, 0] != 0]; T = P[:, 0]/1e9; raw = np.load(run/"stamps.npy")[:714, 0]; n = int((raw > 0).sum()); st = (raw-t0)/1e9
    x = [g.reference_camera@C.mat(p) for p in P[:, 2:]]; s = min(sym, key=lambda s: C.angle((IR[0]@x[8]@s)[:3, :3])); wr = np.load(run/"wrist.npy")[:714].reshape(-1, 2, 7).astype(float); cmd, jo = np.load(run/"cmd.npy")[:714, 14:].astype(float), np.load(run/"joints.npy")[:714, 14:].astype(float)
    o = np.full((len(KS), 53), np.nan, np.float32); o[:, 12] = 0
    for i, k in enumerate(KS):
        if k+1 >= n: break
        M = x[min(np.searchsorted(T, st[k+1]), len(x)-1)]@s; c = max(0, k+1-10); D = (IR[c]@M)[:3, :3]
        o[i, :3] = Rot.from_matrix(D).as_rotvec(degrees=True); o[i, 3:6] = Wm@(1000*(M[:3, 3]-ref[c, :3])); o[i, 6:12] = ((1000*(wr[k+1, :, :3]-wref[c, :, :3]))@Wm.T).ravel(); o[i, 12] = 1; o[i, 13:] = np.degrees(cmd[k]-jo[k])
    p = meta["policy"]; return r, f"{p['run'].replace('new1_','')}_{p['iteration']}", n, o
if __name__ == '__main__':
    print("wrist reference", WK, wref.shape); RR = sorted(p.name for p in Path(W+"ruler/runs").glob("2026*") if (p/"stamps.npy").exists())
    with Pool(6) as p: X = [x for x in p.map(robot, RR)]
    np.savez(W+"ruler/robot.npz", runs=[x[0] for x in X], policy=[x[1] for x in X], steps=[x[2] for x in X], rec=np.stack([x[3] for x in X]))
    for r, p, n, o in X:
        a = np.linalg.norm(o[:, :3], axis=1); q = np.linalg.norm(o[:, 3:6], axis=1); f = lambda v, i: "%4.0f" % v[i] if v[i] == v[i] else "   ."
        print(r[4:], "%-9s" % p, "steps %3d" % n, "turn error at 1,2,..14 s", "".join(f(a, i) for i in range(10, 143, 10)), "| wrist err med mm", np.nanmedian(np.abs(o[:, 6:12]), 0).round(0).astype(int).tolist(), "| load med", round(float(np.nanmedian(np.abs(o[:, 13:]))), 1))
