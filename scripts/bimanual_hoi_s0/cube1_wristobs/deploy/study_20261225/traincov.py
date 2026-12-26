# traincov.py: do the robot runs lie inside what the training draws?  same policy, rec columns of robot_feat.py; per signal and window: robot median against the 5-95 % range (and full range) over the training's random worlds
import numpy as np,sys; W="/DATA/dexgym/wristobs/tmp/"; z=np.load(W+"ruler/robot.npz"); K=np.arange(0,141)*5/50; WIN=((2,4.8),(4.8,8),(8,10),(10,11.4),(11.4,13.8)); N="Lth Lin Lmi Lri Lli Rth Rin Rmi Rri Rli".split(); L={}; tot={}
def F(r):   # runs x 141 x 53
    r=np.asarray(r,float)[:,:141].copy(); r[r[...,12]<.5]=np.nan; r[~np.isfinite(r[...,12])]=np.nan; o={}
    e=np.linalg.norm(r[...,:3],axis=-1)
    for a,b in WIN:
        w=(K>=a)&(K<b); k="%g-%g"%(a,b); o["turn error median",k]=np.nanmedian(e[:,w],1); o["turn error worst",k]=np.nanmax(e[:,w],1)
        for i,x in enumerate("xyz"): o["turn about block "+x,k]=np.nanmedian(r[:,w,i],1); o["place "+x+" mm",k]=np.nanmedian(r[:,w,3+i],1)
        for h in (0,1):
            for i,x in enumerate("xyz"): o["wrist "+"LR"[h]+x+" mm",k]=np.nanmedian(r[:,w,6+3*h+i],1)
        for f in range(10):
            for j in range(4): o["load "+N[f]+str(j+1),k]=np.nanmedian(r[:,w,13+4*f+j],1)
            o["push "+N[f],k]=np.nanmean(np.abs(r[:,w,13+4*f:17+4*f]).sum(-1),1)
    return o
for p,t in (("fc_46000","tr_fc_46000"),("k8_22000","tr_k8_22000")):
    c=np.load(W+"m2/c/%s.npz"%t,allow_pickle=True); S=c["rec"]; ok=c["alive"]|c["good"]; print(p,"training worlds",len(S),"kept",int(ok.sum()),"| lost at s",np.round(np.sort(c["at"][~ok])/50,1).tolist()[:40]); i=z["policy"]==p; A,B=F(z["rec"][i]),F(S)
    for k in A:
        with np.errstate(all="ignore"): m=np.nanmedian(A[k]); lo,hi=np.nanpercentile(B[k],[5,95]); mn,mx=np.nanpercentile(B[k],[1,99]); c0=np.nanmedian(B[k])
        g=k[0].split(" ")[0]; q=tot.setdefault((p,g),[0,0,0]); q[0]+=1; q[1]+=not lo<=m<=hi; q[2]+=not mn<=m<=mx; L.setdefault(k,[]).append((m,c0,lo,hi,0 if lo<=m<=hi else np.sign(m-hi)))
for k,(n,a,b) in tot.items(): print("%-9s %-7s robot median outside the middle 90 %% of the training worlds %3.0f %%, outside 98 %% %3.0f %%  (of %d)"%(*k,100*a/n,100*b/n,n))
print("outside for both policies, same side: robot (training median; 5-95 %)")
for k,v in L.items():
    if len(v)==2 and v[0][4]*v[1][4]>0: print("  %-20s %-9s"%k," | ".join("%6.1f (%5.1f; %5.1f..%5.1f)"%x[:4] for x in v))
