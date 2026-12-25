# from-zero k6_20000 (runs at 6 deg) against the six runs of fc_46000: how far off, how long, which way, how shaky
import numpy as np
z=np.load("deep20.npz",allow_pickle=True); ea,eb,qa,qb=[z[k].astype(float) for k in ("ea","eb","qa","qb")]; A=[str(x)[-6:] for x in z["A"]]; B=[str(x)[-6:] for x in z["B"]]
an=lambda e:np.linalg.norm(e[...,3:],axis=-1); mm=lambda e:np.linalg.norm(e[...,:3],axis=-1)
def row(e): a=an(e); m=mm(e); n=np.isfinite(a).sum(1)*.02; return n,np.nanmean(a,1),np.nanmean(m,1),[(a>t).sum(1)*.02 for t in (15,20,30)],np.nanmax(a,1),np.nanmax(m,1)
for t,e,N in (("new",ea,A),("fc46",eb,B)):
    n,a,m,o,x,y=row(e)
    for i,r in enumerate(N): print("%-5s %s %5.1f s | mean %.1f deg %.1f mm | seconds over 15/20/30 deg: %.1f %.1f %.1f | max %.0f deg %.0f mm"%(t,r,n[i],a[i],m[i],o[0][i],o[1][i],o[2][i],x[i],y[i]))
for t,e in (("sim k6",qa),("sim fc46",qb)): n,a,m,o,x,y=row(e); print("%-8s mean %.1f deg %.1f mm | over 15/20/30: %.1f %.1f %.1f | max median %.0f 95%% %.0f"%(t,np.median(a),np.median(m),*[np.median(k) for k in o],np.median(x),np.percentile(x,95)))
full=[i for i in range(len(ea)) if np.isfinite(an(ea)[i]).sum()>690]
print("mean deg in 0.5 s windows (robot k6 full runs | robot fc46 | sim k6 | sim fc46)")
for k in range(100,700,25): s=slice(k,k+25); print("%4.1f"%(k*.02)," ".join("%3.0f"%v for v in np.nanmean(an(ea)[full][:,s],1)),"|"," ".join("%3.0f"%v for v in np.nanmean(an(eb)[:,s],1)),"| %3.0f | %3.0f"%(np.median(np.nanmean(an(qa)[:,s],1)),np.median(np.nanmean(an(qb)[:,s],1))))
print("direction (block axes x,y,z long) at peaks of k6 full runs")
for i in full:
    a=an(ea)[i]; 
    for lo,hi in ((200,240),(530,650)): k=lo+int(np.nanargmax(a[lo:hi])); print(A[i],"%.2f s"%(k*.02),ea[i,k].round(0).tolist())
