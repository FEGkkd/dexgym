"""valid.py make HANDS TAG M | valid.py show TAG...: whole clip, the policies known from the robot (and the new ones) on the fitted hands.
12-23 policies ran on the robot without the corrections of the finger zeros and the hands' offset: for them the hand gets these measured errors on top (groups name '... raw')."""
import sys, json, numpy as np; W = "/DATA/dexgym/wristobs/tmp/m2/c/"
POL = {"v42": [[0, "v_42000"]], "s39": [[0, "s_39000"]], "x41": [[0, "x_41000"]], "h1": [[0, "s_39000"], [290, "x_41000"]], "fa44": [[0, "fa_44000"]], "fc46": [[0, "fc_46000"]]}
ROB = {"v42": "6 of 6 (7th: localisation gap)", "s39": "0 of 5", "x41": "0 of 2, both lost in the first turn", "h1": "9 of 9 (10th: localisation gap)"}
if sys.argv[1] == "make":
    json.dump({"m": int(sys.argv[4]), "seed": 400, "hands": sys.argv[2]+"_hands.npz", "start": [0, 6, 0, 8], "groups": [{"name": k, "nets": v} for k, v in POL.items()]}, open(W+sys.argv[3]+".json", "w"))
else:
    import fit as F; np.seterr(all="ignore"); R = F.robot(); f = lambda a: "".join("%4.0f" % x for x in a); n3 = lambda a: np.linalg.norm(a[..., :3], axis=-1)
    for t in sys.argv[2:]:
        z = np.load(W+t+".npz", allow_pickle=True); m = int(z["m"]); print("==", t)
        for i, k in enumerate(z["names"]):
            k = str(k); s = slice(i*m, i*m+m); a = z["at"][s]/50; g = z["good"][s]; w, l = F.windows(z["rec"][s]); e = [((a >= x) & (a < y)).sum() for x, y in ((0, 4.6), (4.6, 5.8), (5.8, 8.6), (8.6, 10.6), (10.6, 99))]
            print("%-5s success %3.0f %%  lost before 4.6/5.8/8.6/10.6/later %s   robot: %s" % (k, 100*g.mean(), [round(100*x/m) for x in e], ROB.get(k, "-")))
            print("   sim turn error per 0.5 s  ", f(np.nanmedian(n3(w), 0))); 
            if k in R: print("   robot                     ", f(np.nanmedian(n3(R[k][0]), 0)))
            print("   sim block position mm     ", f(np.nanmedian(np.linalg.norm(w[..., 3:6], axis=-1), 0)))
            if k in R: print("   robot                     ", f(np.nanmedian(np.linalg.norm(R[k][0][..., 3:6], axis=-1), 0)))
