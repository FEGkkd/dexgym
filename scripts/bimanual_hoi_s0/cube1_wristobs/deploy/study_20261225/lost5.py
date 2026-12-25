# [TAG=s6] lost5.py NAME...: exam set runs that lost the block: when, per group
import sys,glob,os,numpy as np; B="/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/"
for p in sys.argv[1:]:
    out=[]
    for g in ("main","slip","old","wide","slick","short"):
        T=[]
        for f in glob.glob(B+os.environ.get("TAG","s6")+f"_{p}/{g}_{p}__*/hands.npz"):
            try: n=len(np.load(f)["cube"])
            except Exception: continue
            if n<714: T.append(n/50)
        out.append(g+" "+"/".join(str(x) for x in np.histogram(T,(0,4.6,5.8,8.6,10.6,20))[0]))
    print(p,"lost before 4.6 s, 5.8, 8.6, 10.6, later:"," | ".join(out))
