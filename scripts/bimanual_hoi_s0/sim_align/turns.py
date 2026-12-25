"""turns.py: block error of every policy, robot against the exam hands, by time and block axis (same clock on both sides)."""
from common import *
np.set_printoptions(linewidth=220, suppress=True); t = np.arange(N)/50+.02
WIN = ((2, 3.6), (3.6, 4.6), (4.6, 6), (6, 8), (8, 10), (10, 11.4), (11.4, 13), (13, 14.2))
w = np.degrees(Rot.from_matrix(IREF[goal(np.arange(N-1))][:, :3, :3]@np.stack([C.mat(p) for p in ref])[goal(np.arange(1, N))][:, :3, :3]).as_rotvec())*50
print("reference turning speed deg/s (block axes), median |w| per window:", [(a, b, np.abs(w[(t[:-1] >= a) & (t[:-1] < b)]).mean(0).round().tolist(), int(np.linalg.norm(w[(t[:-1] >= a) & (t[:-1] < b)], axis=1).max())) for a, b in WIN])
if __name__ == "__main__":
    for p in ("fc_46000", "v_42000", "k6_20000", "k8_22000"):
        R = [robot(r) for r in RUNS[p]]; E = {"robot": stack(R, "e"), **{g: stack([s for s in sims(p, g) if s["kept"]], "e") for g in ("main", "old")}}
        print("==", p, {k: len(v) for k, v in E.items()}, "| robot control period ms", round(1e3*np.median(np.diff(R[0]["t"])), 2), "length of the runs s", [round(r["t"][-1], 2) for r in R])
        for a, b in WIN:
            i = (t >= a) & (t < b); f = lambda e: np.linalg.norm(e[:, i, 3:], axis=-1); line = []
            for k, e in E.items():
                m = np.nanmedian(np.nanmedian(f(e), 1)); hi = np.nanmedian(np.nanmax(f(e), 1)); v = np.nanmedian(e[:, i, 3:], 1); pm = np.nanmedian(np.linalg.norm(e[:, i, :3], axis=-1)); line.append("%-5s med %4.1f max %4.1f xyz %s sd %s mm %.1f" % (k, m, hi, np.nanmedian(v, 0).round(0).astype(int), np.nanstd(v, 0).round(0).astype(int), pm))
            print("  %4.1f-%4.1f" % (a, b), " | ".join(line))
