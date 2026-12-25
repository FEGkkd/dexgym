# arm command-angle error by time window (right wrist joints 5 and 6), per policy, two-arm simulation; and the robot's joint speed there
import numpy as np,glob,os,sys; from multiprocessing import Pool
B="/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/"
def one(f):
    a=np.load(f); t=np.linspace(0,14.3,len(a)); e=np.degrees(abs(a[:,:14]-a[:,14:28]))[:, [11,12]]
    if len(a)==0: return None
    return np.array([[e[(t>=x)&(t<x+.2)].max(0) if ((t>=x)&(t<x+.2)).any() else [0,0]][0] for x in np.arange(3.,7.,.2)])
if __name__=="__main__":
    R={}
    with Pool(8) as p:
        for k in sys.argv[1:]:
            fs=[f for f in sorted(glob.glob(B+f"my_mjw_*/{k}__*/arms.npy")) if os.path.getsize(f)>2e6][:64]; r=[x for x in p.map(one,fs) if x is not None]; R[k]=np.stack(r)
    print("share of hands with R5 or R6 more than 4.4 deg behind, per 0.2 s window; in brackets median of the larger"); print("  t  ","".join("%16s"%k for k in R))
    for i,x in enumerate(np.arange(3.,7.,.2)): print("%.1f  "%x,"".join("%9.2f (%.1f) "%((v[:,i].max(1)>4.4).mean(),np.median(v[:,i].max(1))) for v in R.values()))
