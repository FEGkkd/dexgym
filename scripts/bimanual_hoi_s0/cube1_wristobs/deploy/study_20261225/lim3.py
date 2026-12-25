import numpy as np, glob, os, armexam as A
for p in ("fc_46000","k6_20000"):
    F=[f for f in sorted(glob.glob(A.B+f"my_mjs_*/{p}__*/arms.npy")) if os.path.getsize(f)>3e5][:32]; E,n=A.err(F); m=E.max(2); o=m>3
    print(p,"hands over 3 deg: %d of %d, first at median %.1f s (%.1f-%.1f), share of time over 3: %.0f %%"%(o.any(1).sum(),len(F),*np.percentile(o.argmax(1)*A.T,[50,0,100]),100*o.mean()))
