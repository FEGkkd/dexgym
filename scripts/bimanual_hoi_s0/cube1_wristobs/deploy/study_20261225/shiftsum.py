import numpy as np; from scipy.optimize import least_squares as LS
np.set_printoptions(precision=1,suppress=True,linewidth=200); z=np.load("/DATA/dexgym/wristobs/tmp/m2/shift.npz",allow_pickle=True); T=z["T"]/50; Q=[k[:-5] for k in z.files if k.endswith("|robG")]; NM="Lth Lin Lmi Lri Lli Rth Rin Rmi Rri Rli".split()
def data(q,s,runs=None):
    g=z[q+"|robG"] if runs is None else z[q+"|robG"][runs]; N,P,R,X=(z[q+"|rob"+c] if runs is None else z[q+"|rob"+c][runs] for c in "NPRX"); S=np.median(z[q+"|simG"],0); tch=(z[q+"|simG"]<1.5).mean(0)>.8; o=[]
    for r in range(len(g)):
        for f in range(5*s,5*s+5):
            ok=tch[:,f]&np.isfinite(g[r,:,f])&(np.abs(g[r,:,f])<15)
            for i in np.flatnonzero(ok): o.append((g[r,i,f]-S[i,f],N[r,i,f],R[r,i,s],P[r,i,f]-X[r,i,s],f,i))
    return o
def fit(o,frame,rot=True):
    y=np.array([a[0] for a in o]); A=[]
    for a in o:
        n=a[1]; B=a[2] if frame=="hand" else np.eye(3); c=1000*np.cross(a[3],n)*np.pi/180; A.append(np.r_[-(n@B),-(c@B)] if rot else -(n@B))
    A=np.array(A); r=LS(lambda x:A@x-y,np.zeros(A.shape[1]),loss="soft_l1",f_scale=2.); return r.x,np.median(np.abs(y)),np.median(np.abs(y-A@r.x)),A,y
for s,h in ((0,"LEFT"),(1,"RIGHT")):
    allo=sum((data(q,s) for q in Q),[])
    for fr in ("hand","lab"):
        x,a,b,A,y=fit(allo,fr); x3,_,b3,_,_=fit(allo,fr,False); print(h,fr,"n",len(y),"shift mm",x[:3],"turn deg",x[3:],"| median |difference| %.1f -> %.1f mm (shift only %s: %.1f)"%(a,b,x3,b3))
    for q in Q:
        x,a,b,A,y=fit(data(q,s),"hand"); print("   ",q,"shift",x[:3],"turn",x[3:],"%.1f -> %.1f"%(a,b),"| shift only",fit(data(q,s),"hand",False)[0])
    for q in Q[:2]: print("    per run",q,[np.round(fit(data(q,s,[r]),"hand",False)[0],1).tolist() for r in range(len(z[q+"|robG"]))])
    x=fit(allo,"hand"); f=np.array([a[4] for a in allo]); print("    per finger median difference before / after:",{NM[k]:(round(float(np.median(x[4][f==k])),1),round(float(np.median((x[4]-x[3]@x[0])[f==k])),1),int((f==k).sum())) for k in range(5*s,5*s+5) if (f==k).sum()>20})
