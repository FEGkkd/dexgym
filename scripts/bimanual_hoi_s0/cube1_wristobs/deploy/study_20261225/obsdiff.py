"""obsdiff.py TAG GROUP NET SIDE AXIS RUNS...: which part of the observation makes the network ask for another wrist position on the robot than in the simulation?
Integrated gradients of the wrist command's offset (mm, lab axis) from the median simulated observation to the median robot observation, summed per block of the observation."""
import sys, json, numpy as np, torch; W = "/DATA/dexgym/wristobs/tmp/"; tag, grp, net = sys.argv[1:4]; S, AX = int(sys.argv[4]), int(sys.argv[5]); RUNS = sys.argv[6:]
z = np.load(W+"m2/c/"+tag+".npz", allow_pickle=True); m = int(z["m"]); g = [str(n) for n in z["names"]].index(grp); KO = z["obs_k"].tolist(); O = np.asarray(z["obs"][g*m:(g+1)*m], np.float32)
b = np.load(f"/DATA/dexgym/wristobs/code/artifacts/cube_new1/deploy/new1_{net}_low.npz"); f = lambda k: torch.as_tensor(b[k]).float(); mean, std = f("norm_mean"), f("norm_std"); L = [(f(f"w{i}"), f(f"b{i}")) for i in range(4)]
from scipy.spatial.transform import Rotation as Rot
Wm = np.asarray(b["world_from_reference"])[:3, :3]
def act(o):
    x = (o-mean)/std
    for i, (w, c) in enumerate(L):
        x = x@w.T+c
        if i < 3: x = torch.nn.functional.elu(x)
    return torch.tanh(x)
C, o = [], 0
for h in "LR":
    for n, l in (("ref wrist", 90), ("ref fingers", 200), ("ref block", 90), ("block seen", 36), ("angles", 20), ("speeds", 20), ("wrist speed", 6), ("down", 3), ("past actions", 130)): C.append((h+" "+n, o, o+l)); o += l
C.append(("wrist to wrist", o, o+9)); assert o+9 == 1199
R = np.stack([np.load(W+"ruler/obs/"+r+".npy")[KO] for r in RUNS])
for ki, k in enumerate(KO):
    d3 = torch.as_tensor((Wm@Rot.from_quat(b["wrist_ref"][max(0, k-9), S, 3:]).as_matrix())[AX]*25.).float(); val = lambda y: y[..., 40+3*S:43+3*S]@d3
    s, r = torch.as_tensor(np.median(O[:, ki], 0)), torch.as_tensor(np.median(R[:, ki], 0)); d = r-s; a = torch.stack([s+(i+.5)/48*d for i in range(48)]).requires_grad_(True); G, = torch.autograd.grad(val(act(a)).sum(), a); at = (G.mean(0)*d).numpy()
    v = val(act(torch.as_tensor(O[:, ki]))).numpy(); sd = O[:, ki].std(0)+.02*std.numpy(); T = sorted([(at[i:j].sum(), n, float(np.mean(np.abs(d[i:j].numpy())/sd[i:j]))) for n, i, j in C], key=lambda t: -abs(t[0]))
    print("control %3d: asked offset mm robot %s sim %.1f +- %.1f |" % (k, [round(float(val(act(torch.as_tensor(x)))), 1) for x in R[:, ki]], v.mean(), v.std()), "; ".join("%s %+.1f (%.1f sd)" % t[::1][1:2]+() if 0 else "%s %+.1f (%.1f sd)" % (t[1], t[0], t[2]) for t in T[:6]))
    if "-v" in sys.argv: pass
    for t in T[:2]:
        n, i, j = next(c for c in C if c[0] == t[1]); q = np.argsort(-np.abs(at[i:j]))[:5]; print("      ", n, "columns", ["%d: %+.1f (robot %.3f sim %.3f sd %.3f)" % (x, at[i+x], r[i+x], s[i+x], O[:, ki, i+x].std()) for x in q])
