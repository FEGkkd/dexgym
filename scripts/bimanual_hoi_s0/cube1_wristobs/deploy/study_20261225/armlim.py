# largest arm command-angle error (deg, limit 5) per policy in the two-arm simulation, and the arm joint speeds of the robot runs around the stop
import numpy as np,glob,os; from multiprocessing import Pool
B="/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/"
def one(f): a=np.load(f); e=np.degrees(abs(a[:,:14]-a[:,14:28])); n=len(e); s=int(.1*n/14.3); return e.max(),int(e.max(0).argmax()),e.max(1).argmax()/max(n,1)*14.3,np.percentile(e.max(1),99),(e.max(1)>4.5).mean()
if __name__=="__main__":
    with Pool(8) as p:
        for k in ("v_42000","fc_46000","k4_15000","k4_17000","k4_20000"):
            fs=sorted(glob.glob(B+f"my_mjw_*/{k}__*/arms.npy"))[:64]
            if not fs: print(k,"none"); continue
            r=np.array(p.map(one,fs)); print(k,len(fs),"largest error deg: median %.2f, 95 %% %.2f, max %.2f | joint"%(np.median(r[:,0]),np.percentile(r[:,0],95),r[:,0].max()),np.bincount(r[:,1].astype(int),minlength=14).tolist(),"| time s median %.1f"%np.median(r[:,2]),"| 99th pct of time %.2f"%np.median(r[:,3]),"| share of time over 4.5: %.4f"%r[:,4].mean())
    from pathlib import Path
    W="/DATA/dexgym/wristobs/tmp/flip/runs/"; JN=[f'{h}{i+1}' for h in 'LR' for i in range(7)]
    for r in sorted(os.listdir(W)):
        if not r.startswith("20261225"): continue
        q=np.degrees(np.load(W+r+"/joints.npy")[:,:14]); n=int((np.load(W+r+"/info.npy")[:,0]>0).sum()); q=q[:n]; v=np.gradient(q,axis=0)*50; a=abs(v); w=slice(215,min(n,245)); print(r[-6:],n,"fastest",*["%s %.0f@%.1f"%(JN[j],a[20:,j].max(),(20+a[20:,j].argmax())/50) for j in np.argsort(-a[20:].max(0))[:3]],"| 4.3-4.9 s right deg/s",a[w,7:].max(0).round(0).astype(int).tolist(),"| last 5 ticks R",v[n-5:,7:].mean(0).round(0).astype(int).tolist() if n<700 else "")
