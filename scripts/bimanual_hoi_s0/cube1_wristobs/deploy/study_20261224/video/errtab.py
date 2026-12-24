# errtab.py RUNS_DIR RUN...: block against its reference over the whole 14.3 s of the policy (runtab.py's method, all localizer poses)
import sys,subprocess,re,json,numpy as np
src=open('runtab.py').read().split("for t in np.arange(.5")[0]
for r in sys.argv[2:]:
    sys_argv=sys.argv; import io,contextlib
    sys.argv=['x','pose_core_new.py','../../code/artifacts/cube_new1/deploy/new1_h1_41000_low.npz',sys_argv[1],r]; g={}
    with contextlib.redirect_stdout(io.StringIO()): exec(compile(src,'runtab','exec'),g)
    o=g['o']; sys.argv=sys_argv; a=o[(o[:,0]>=0)&(o[:,0]<=14.28)]; e=o[(o[:,0]>=14.08)&(o[:,0]<=14.28)]
    np.save(f'/DATA/dexgym/wristobs/tmp/video/err_{r}.npy',o)
    q=lambda x:f"mean {x.mean():5.1f}  95% {np.percentile(x,95):5.1f}  max {x.max():5.1f}"
    print(f"{r} n {len(a)} | deg {q(a[:,3])} at {a[a[:,3].argmax(),0]:.2f} s, end {np.median(e[:,3]):.1f} | mm {q(a[:,2])} at {a[a[:,2].argmax(),0]:.2f} s, end {np.median(e[:,2]):.1f}")
