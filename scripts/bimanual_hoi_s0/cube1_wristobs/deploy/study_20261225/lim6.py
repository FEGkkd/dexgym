import numpy as np, glob, os, armexam as A
for g in ("my_mjs_*/fc_46000","my_mjs_*/k6_20000","my_mj[swv]_*/k4_15000","my_mjs_*/v_42000","my_mjs_*/k8_22000","my_mjs_*/s_39000","my_mjsv35lp10_*/fc_46000","my_mjsv35lp10_*/k6_20000"):
    F=[f for f in sorted(glob.glob(A.B+g+"__*/arms.npy")) if os.path.getsize(f)>3e5][:47]
    if not F: print(g,"none"); continue
    E,n=A.err(F); m=E.max((1,2)); print("%-28s n %d largest error median %.2f max %.2f | hands over 4.9: %3.0f %%  over 5.5: %3.0f %%  over 5.9: %3.0f %%"%(g,len(F),np.median(m),m.max(),*[100*(m>k).mean() for k in (4.9,5.5,5.9)]))
