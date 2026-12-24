# what the robot runs say about timing and localisation (records only)
import numpy as np,glob,json,csv
from scipy.spatial.transform import Rotation as R
def guess(s,p):
    P=set(p[:,0].astype(np.int64)//1000); S=np.unique(s[:,5].astype(np.int64)); S=S[S>0][::7]; best=(0,0)
    for x in p[-900:,0]:
        for y in (S[-1],S[len(S)//2]):
            t=int(y-x); m=sum(int(z-t)//1000 in P for z in S[-40:])
            if m>best[0]: best=(m,t)
    return best[1]
rows=[]; allint=[]; allage=[]; allj=[]; allr=[]
for d in sorted(glob.glob("/DATA/dexgym/wristobs/tmp/flip/runs/2026*")):
    s=np.load(d+"/stamps.npy"); p=np.load(d+"/poses.npy"); info=np.load(d+"/info.npy")
    run=info[:,0]>0; t=s[run,0]/1e6; dt=np.diff(t); age=info[run,2]; age=age[np.isfinite(age)]
    p=p[np.linalg.norm(p[:,5:9],axis=1)>.5]; _,k=np.unique(p[:,0],return_index=True); p=p[k]
    m=glob.glob(d+"/meta.json"); t0=int(json.load(open(m[0]))["t0"]) if m else guess(s,p); lo=int(s[run,0][0])-t0; hi=int(s[run,0][-1])-t0
    w=p[(p[:,0]>=lo)&(p[:,0]<=hi)]
    if len(w)<50: print(d[-15:],"few poses",len(w)); continue
    g=np.diff(w[:,0])/1e6; q=R.from_quat(w[:,5:9]); 
    # frame noise: distance of each pose to the mean of its two neighbours (constant velocity removed)
    ok=(g[:-1]<40)&(g[1:]<40); f=(w[1:-1,0]-w[:-2,0])/(w[2:,0]-w[:-2,0]); pos=w[1:-1,2:5]-(w[:-2,2:5]+f[:,None]*(w[2:,2:5]-w[:-2,2:5])); ro=(q[:-2].inv()*q[2:]).as_rotvec(); mid=q[:-2]*R.from_rotvec(ro*f[:,None]); e=np.degrees((mid.inv()*q[1:-1]).magnitude()); pm=1000*np.linalg.norm(pos,axis=1)
    pm,e=pm[ok]/np.sqrt(1.5),e[ok]/np.sqrt(1.5)
    rows.append([d[-15:],int(run.sum()),*np.percentile(dt,[2,50,98]).round(1),round(dt.max(),1),round(1000/np.median(g),1),*np.percentile(age,[50,95]).round(1),round(age.max(),1),int((g>60).sum()),round(g.max(),0),*np.percentile(pm,[50,95]).round(2),*np.percentile(e,[50,95,99]).round(2)])
    allint+=dt.tolist(); allage+=age.tolist(); allj+=pm.tolist(); allr+=e.tolist()
H="run controls dt_p2 dt_p50 dt_p98 dt_max pictures_hz age_p50 age_p95 age_max gaps_over_60ms longest_gap_ms noise_mm_p50 noise_mm_p95 noise_deg_p50 noise_deg_p95 noise_deg_p99".split()
csv.writer(open("robot_timing_localisation.csv","w")).writerows([H]+rows); print(*H); [print(*r) for r in rows]
print("all: dt",np.percentile(allint,[.1,1,50,99,99.9,100]).round(1),"over 30 ms",sum(np.array(allint)>30),"of",len(allint),"age",np.percentile(allage,[5,50,95,99,100]).round(1),"mm",np.percentile(allj,[50,90,99]).round(2),"deg",np.percentile(allr,[50,90,99]).round(2))
