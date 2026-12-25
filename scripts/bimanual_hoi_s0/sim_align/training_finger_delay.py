"""training_finger_delay.py: the same regression on the training simulation."""
# delay of the fingers in the TRAINING simulation: command minus reading against finger speed, fingers in the air, same policy and same instants as the robot runs
import sys,glob; from common import *
D=DATA; KS=np.arange(0,141)*5
def slope(L,v,free):   # L (141,40) mean load, v (141,40) deg/s, free (141,40)
    a=b=0; out=[]
    for j in range(40):
        f=free[:,j]&np.isfinite(L[:,j])
        if f.sum()<12: continue
        x=v[f,j]-v[f,j].mean(); y=L[f,j]-L[f,j].mean(); a+=(x*y).sum(); b+=(x*x).sum()
        if (x*x).mean()>15**2: out.append((x*y).sum()/(x*x).sum())
    return 1000*a/b,1000*np.median(out),len(out)
for p,ts in (('fc_46000',('tr_fc_46000','tz_fc_46000')),('k8_22000',('tr_k8_22000','tz_k8_22000'))):
    R=[robot(r) for r in RUNS[p]]; q=np.degrees(np.mean([x['q'] for x in R],0)); v=np.gradient(q,axis=0)*50; v=v[KS]; G=np.nanmean([np.load(D/f'tracks/{r}.npz')['L'][:,:,0] for r in RUNS[p]],0); g=np.where(np.isfinite(G),G,30); fr=np.stack([[g[max(k-3,0):k+3,i].min()>5 for i in range(10)] for k in KS]); fr=np.repeat(fr,4,1); fr[:12]=False; fr[138:]=False
    Lr=np.degrees(np.mean([x['cmd'][KS]-x['q'][KS] for x in R],0)); print(p,'robot   ms %.0f (median joint %.0f, n %d)'%slope(Lr,v,fr))
    E=[s for s in sims(p) if s['kept']]; vs=np.degrees(np.mean([np.gradient(s['q'],axis=0)*50 for s in E],0)); vs=np.r_[vs[:1],vs[:-1]][KS]; Le=np.degrees(np.mean([(s['cmd']-np.r_[s['q'][:1],s['q'][:-1]])[KS] for s in E],0)); print(p,'exam    ms %.0f (median joint %.0f, n %d) with its own speed; with the robot\'s speed %.0f'%(*slope(Le,vs,fr),slope(Le,v,fr)[0]))
    for t in ts:
        z=np.load(D/f'c/{t}.npz',allow_pickle=True); X=np.asarray(z['rec'],float)[:,:141].copy(); X[X[...,12]<.5]=np.nan; Lt=np.nanmean(X[...,13:],0); print(p,t,'ms %.0f (median joint %.0f, n %d), with the robot\'s speed'%slope(Lt,v,fr))
