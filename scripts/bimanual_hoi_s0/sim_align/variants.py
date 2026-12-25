"""variants.py FIT.npz NAME...: single changes of the simulated contact, tested in the short replay of all fitted and kept-out runs.  Prints the turn error 0.2 and 0.5 s after release, for all times and for the second turn (3.6 to 4.6 s),
and how much higher or lower the simulated block then is than the recorded one.  ON=all, test (kept out of the fit) or unseen (runs of 2026-12-24 no fit has used)."""
import sys
import replay as RP
from fit import *
base = RP.build; FN = [f"{'lr'[i//5]}_finger{i%5+1}_" for i in range(10)]; KEY = "Lth Lin Lmi Lri Lli Rth Rin Rmi Rri Rli".split()


def change(c, v):
    """v: list of KEY:VALUE"""
    c = dict(c); c["mu"] = np.array(c["mu"], float); c["strength"] = np.array(c["strength"], float); c["more"] = []
    for x in v:
        k, a = x.split(":")
        if k.startswith("mu_"): c["mu"][KEY.index(k[3:])] *= float(a)
        elif k.startswith("kp_"): i = KEY.index(k[3:]); c["strength"][4*i:4*i+4] *= float(a)
        elif k == "tors": c["tors"] = (c["tors"][0]*float(a), c["tors"][1])
        elif k == "roll": c["tors"] = (c["tors"][0], c["tors"][1]*float(a))
        elif k in ("glove", "soft", "hfric", "lag"): c[k] = np.asarray(c[k])*float(a) if k == "hfric" else c[k]*float(a)
        elif k == "skin": c["skin"] = [float(z) for z in a.split("/")]
        else: c["more"].append((k, a))
    return c


def built(c):
    m = base(c); n = lambda g: mj.mj_id2name(m, mj.mjtObj.mjOBJ_GEOM, g) or ""
    for k, a in c.get("more", ()):
        if k == "mesh":   # the real outline of the second and third links as well as the capsules (the tree of the bodies leaves out what did not collide when the model was made, so no mid phase)
            m.opt.disableflags |= mj.mjtDisableBit.mjDSBL_MIDPHASE
            for g in range(m.ngeom):
                if n(g).endswith("_mesh_disabled") and "link1" not in n(g):
                    s = mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, n(g)[:-14]); m.geom_contype[g], m.geom_conaffinity[g] = m.geom_contype[s], m.geom_conaffinity[s]
                    for f in ("friction", "solimp", "solref", "margin", "gap", "condim", "priority"): getattr(m, "geom_"+f)[g] = getattr(m, "geom_"+f)[s]
        elif k == "size":   # edges, mm
            for g in CG:
                if m.geom_type[g] == 6: m.geom_size[g] = np.array([float(z) for z in a.split("/")])[[0, 0, 1]]*5e-4
        elif k == "imp": m.opt.impratio = float(a)
        elif k == "cone": m.opt.cone = int(a)
        elif k.startswith("glove_"): 
            for g in FG[KEY.index(k[6:])]: m.geom_margin[g] *= float(a)
        else: raise ValueError(k)
    return m


RP.build = built


def g(a):
    v, r, x0 = a; x = flown(r)
    try: y = replay(x, change(case(x0), v), ahead=25, at=(10, 25))
    except Exception as e: return repr(e)
    d = y["drift"]; return y["k"], np.linalg.norm(d[:, 0, 3:], axis=1), np.linalg.norm(d[:, 1, 3:], axis=1), d[:, 1, 2], np.linalg.norm(d[:, 0, :3], axis=1)


if __name__ == "__main__":
    X = np.load(sys.argv[1])["mean"]; V = [[] if a == "as_is" else a.split(",") for a in sys.argv[2:]]; R = dict(all=TRAIN+TEST, test=TEST, unseen="20261224T161133 20261224T130614 20261224T130909 20261224T163822 20261224T164342 20261224T172811 20261224T175227 20261224T192250".split())[os.environ.get("ON", "all")]; rms = lambda v, c=45: np.sqrt(np.mean(np.minimum(np.nan_to_num(v, nan=c), c)**2))
    with Pool(int(os.environ.get("JOBS", 18))) as p: Y = p.map(g, [(v, r, X) for v in V for r in R], chunksize=1)
    for i, a in enumerate(sys.argv[2:]):
        Z = [y for y in Y[i*len(R):(i+1)*len(R)] if not isinstance(y, str)]
        if not Z: print(a, Y[i*len(R)]); continue
        k, s, l, h, t = (np.concatenate([z[j] for z in Z]) for j in range(5)); w = (k >= 180) & (k < 230); print("%-28s all %.2f deg %.2f mm, 0.5 s %.2f deg | second turn %.1f, 0.5 s %.1f deg, height %+.1f mm" % (a, rms(s), rms(t, 20), rms(l), rms(s[w]), rms(l[w]), np.nanmedian(h[w])), flush=True)
