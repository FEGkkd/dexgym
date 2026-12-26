# fitcov.py ROUND...: where do the robot runs still leave the range of the simulated hands of a fit round (rec arrays kept in ROUND_mj.npz)?
import numpy as np,sys; W="/DATA/dexgym/wristobs/tmp/"; src=open(W+"m2/traincov.py").read(); exec(src[:src.index("for p,t in")])
B=dict(fc46="fc_46000",v42="v_42000",k822="k8_22000",k620="k6_20000")
for n in sys.argv[1:]:
    q=np.load(W+"m2/c/%s_mj.npz"%n); L={}; tot={}
    for k,p in B.items():
        i=(z["policy"]==p)&(z["runs"].astype(str)!="20261225T183642"); r=z["rec"][i]; r=r[(r[...,12]>.5).sum(1)>135] if k!="k822" else r; A,S=F(r),F(q[k])
        for key in A:
            m=np.nanmedian(A[key]); lo,hi=np.nanpercentile(S[key],[5,95]); f=[.6 if "turn" in key[0] else .5 if "mm" in key[0] else .25][0]; g=key[0].split(" ")[0]; t=tot.setdefault(g,[0,0]); out=0 if lo-f<=m<=hi+f else np.sign(m-hi); t[0]+=1; t[1]+=out!=0; L.setdefault(key,[]).append((k,m,np.nanmedian(S[key]),out))
    print(n,"robot median outside the simulated 5-95 %:",{g:"%d/%d"%(b,a) for g,(a,b) in tot.items()})
    for key,v in L.items():
        s=sum(x[3] for x in v)
        if abs(s)>=3 and not key[0].startswith("load") or abs(s)>=4: print("   %-20s %-9s"%key,"  ".join("%s %.1f (%.1f)"%x[:3] for x in v))
