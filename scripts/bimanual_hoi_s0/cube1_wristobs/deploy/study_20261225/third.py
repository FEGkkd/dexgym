# third.py: the third turn (10-13.8 s), robot against the fitted simulated hands: sliding by phase, and does the block's error point the same way in every run?
import numpy as np; W="/DATA/dexgym/wristobs/tmp/"; WIN=((2,4.8),(4.8,8),(8,10),(10,11.4),(11.4,13.8)); r=np.load(W+"m2/slip_rob.npz"); s=np.load(W+"m2/slip_sim.npz"); s2=np.load(W+"m2/slip_s2.npz"); t=r["T"]/50
def sh(z,k):
    S=z[k+"|S"]; G=z[k+"|G"]; o=[]
    for a,b in WIN: w=(t>=a)&(t<b); v=S[:,w]; c=np.isfinite(v); o.append("%2.0f%%/%.1f"%(100*(v[c]>3).mean(),c.sum()/(np.isfinite(G[:,w,0]).sum()+1e-9)))
    return "  ".join(o)
print("share of touching fingers sliding / number of touching fingers, per phase",WIN)
for n,a,b in (("fc46","rob:new1_fc:46000","fc_46000"),("k8","rob:new1_k8:22000","k8_22000")): print(n,"robot ",sh(r,a)); print(n,"sim   ",sh(s,"sim:my_mjs_%s/%s"%(b,b))); print(n,"slips2",sh(s2,"sim:slip1/s2_"+b))
z=np.load(W+"ruler/robot.npz"); q=np.load(W+"m2/c/msl1_mj.npz"); K=np.arange(z["rec"].shape[1])*5/50; np.set_printoptions(linewidth=200,suppress=True)
for k,p in dict(fc46="fc_46000",v42="v_42000",k822="k8_22000",k620="k6_20000").items():
    i=(z["policy"]==p)&(z["runs"].astype(str)!="20261225T183642"); R=z["rec"][i].astype(float); S=q[k].astype(float); n=min(R.shape[1],S.shape[1])
    for X in (R,S): X[X[...,12]<.5]=np.nan
    for a,b in ((8,10),(10,11.4),(11.4,13.8)):
        w=(K>=a)&(K<b); m=lambda X:np.nanmedian(X[:,w[:X.shape[1]]],1)
        A,B=m(R),m(S); print("%-5s %4.1f-%4.1f turn xyz robot %s spread %s | sim %s || place robot %s | sim %s"%(k,a,b,np.nanmedian(A[:,:3],0).round(1),np.nanstd(A[:,:3],0).round(1),np.nanmedian(B[:,:3],0).round(1),np.nanmedian(A[:,3:6],0).round(1),np.nanmedian(B[:,3:6],0).round(1)))
    e=np.linalg.norm(R[...,:3],axis=-1); f=np.linalg.norm(S[...,:3],axis=-1); print("      error by time 9.6..14: robot",np.nanmedian(e[:,96:141:4],0).round(0),"sim",np.nanmedian(f[:,96:141:4],0).round(0))
