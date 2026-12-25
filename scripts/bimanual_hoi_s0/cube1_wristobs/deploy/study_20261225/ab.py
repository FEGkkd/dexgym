import numpy as np
from scipy.spatial.transform import Rotation as Q
W="/DATA/dexgym/wristobs/"; F=W+"tmp/flip/runs/"
R="190130 190302 190409 191134 191257 191433 192902 193029".split()
N=["%s%s%d"%(h,f,j) for h in "LR" for f in ("th","in","mi","ri","li") for j in range(4)]
C=[];J=[];S=[];I=[];P=[]
for r in R:
    d=F+"20261225T"+r+"/"; i=np.load(d+"info.npy"); k=int(np.argmax(np.load(d+"stamps.npy")[:,0]>0)); k=0
    C.append(np.load(d+"cmd.npy")[:714]); J.append(np.load(d+"joints.npy")[:714]); I.append(i[:714]); S.append(np.load(d+"stamps.npy")[:714]); P.append(np.load(d+"poses.npy"))
C,J,I=map(np.array,(C,J,I))
print("compute ms p50 p99 | block picture age ms p50 p99 | held steps | tick ms p99 max | poses per s | pose jumps")
for n,r in enumerate(R):
    t=S[n][:,0]/1e6; p=P[n]; p=p[np.isfinite(p).all(1)&(np.abs(p).sum(1)>0)]
    print(r,"%.1f %.1f | %.0f %.0f | %d | %.1f %.1f |"%(*np.percentile(I[n][:,4],[50,99]),*np.nanpercentile(I[n][:,2],[50,99]),(I[n][:,3]>0).sum(),np.percentile(np.diff(t),99),np.diff(t).max()), len(p))
fi=np.r_[14:54]
def cmpw(name,X,a,b,u):
    x=np.degrees(X[:,a:b][:,:,fi]).mean(1); g,m=x[:6],x[6:]; s=g.std(0,ddof=1)+.15; d=m.mean(0)-g.mean(0); z=d/s
    o=np.argsort(-np.abs(z))[:7]; print(name,"%.1f-%.1f s"%(a*.02,b*.02),"; ".join("%s good %.1f+-%.1f bad %.1f %.1f"%(N[k],g[:,k].mean(),g[:,k].std(ddof=1),m[0,k],m[1,k]) for k in o if abs(z[k])>2.5))
for a,b in ((0,15),(15,60),(60,110),(150,200),(300,350),(400,450),(450,500)):
    cmpw("reading",J,a,b,0); cmpw("command-reading",C-J,a,b,0)
print("arms: reading at step 0, deg, difference of bad to good mean, largest", np.degrees(np.abs(J[6:,0,:14]-J[:6,0,:14].mean(0))).max(1).round(2))
