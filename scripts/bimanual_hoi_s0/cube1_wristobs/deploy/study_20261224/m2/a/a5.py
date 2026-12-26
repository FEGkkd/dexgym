# the block in each hand, finger loads and wrists 7.5-13 s: when do the s39000 runs leave the joined runs, and how far is each s39000 run from the joined band; 175429 on its own
import sys; sys.path.insert(0,"/DATA/dexgym/wristobs/tmp/why"); from lib import *; from q4 import blk
FAIL=["130614","130909","175227","175429","175638"]; OK="163822 164134 164342 164458 164723 172811 173151".split(); Wm=WR[:3,:3]
def feat(o):
    b,ok=blk(o); n=len(b); g=np.minimum(np.maximum(np.arange(n)-9,0),704); c=np.degrees(o["cmd"][:,14:]); q=np.degrees(o["joints"][:,14:]); d={}
    e=np.degrees((R.from_quat(oref[g,3:7]).inv()*R.from_quat(b[:,3:])).as_rotvec())
    for k,x in enumerate("xyz"): d["block err "+x]=e[:,k]
    for h,H in ((0,"L"),(1,"R")):
        w=o["wrist"][:,h]; cw=o["cmd"][:,7*h:7*h+7]; r=wref[g,h]; qi=R.from_quat(w[:,3:]).inv(); ri=R.from_quat(r[:,3:]).inv()
        p=1e3*(qi.apply(b[:,:3]-w[:,:3])-ri.apply(oref[g,:3]-r[:,:3])); a=((qi*R.from_quat(b[:,3:]))*(ri*R.from_quat(oref[g,3:7])).inv()).as_rotvec(degrees=True)
        for k,x in enumerate("xyz"): d[f"block in {H} {x} mm"]=p[:,k]; d[f"block in {H} rot {x}"]=a[:,k]
        dp=1e3*(w[:,:3]-r[:,:3])@Wm.T; dc=1e3*(cw[:,:3]-r[:,:3])@Wm.T
        for k,x in enumerate("xyz"): d[f"{H} wrist {x}"]=dp[:,k]; d[f"{H} wrist cmd {x}"]=dc[:,k]
    for j in range(40): d["cmd "+J[j]]=c[:,j]; d["load "+J[j]]=c[:,j]-q[:,j]
    return d
if __name__=="__main__":
    D={r:feat(rec(r)) for r in FAIL+OK}; K=list(D[OK[0]]); T=np.arange(375,651,5); av=lambda r,k,t: D[r][k][t-2:t+3].mean() if len(D[r][k])>t+3 else np.nan
    M={k:np.array([[av(r,k,t) for t in T] for r in FAIL+OK]) for k in K}; nf=len(FAIL)
    # effect size: gap between the groups over the pooled scatter (floor 1 unit), and full separation
    print("largest group differences per window (mean s39000 - mean joined, * no overlap); 175638 only until 9.3 s")
    for a,b in ((7.5,8),(8,8.4),(8.4,8.8),(8.8,9.3),(9.3,9.7),(9.7,10.1),(10.1,10.5),(10.5,10.9),(10.9,11.4),(11.4,12),(12,12.6)):
        i=(T/50>=a)&(T/50<b); L=[]
        for k in K:
            x=np.nanmean(M[k][:,i],1); f,s=x[:nf][~np.isnan(x[:nf])],x[nf:]; sd=np.sqrt((f.var()+s.var())/2+1.); L.append(((f.mean()-s.mean())/sd,k,f.mean(),s.mean(),f.min()>s.max() or f.max()<s.min()))
        L.sort(key=lambda x:-abs(x[0])); print("%4.1f-%4.1f "%(a,b)," ; ".join("%s %+.1f|%+.1f%s"%(k,f,s,"*" if o else "") for _,k,f,s,o in L[:9]))
    print("\n175429 against the other three failures and the joined band, features where it lies inside the joined range and the other three do not (10.4-11.9 s)")
    for a,b in ((9.5,10),(10,10.4),(10.4,10.8),(10.8,11.2),(11.2,11.6),(11.6,12)):
        i=(T/50>=a)&(T/50<b); o=[]
        for k in K:
            x=np.nanmean(M[k][:,i],1); t,oth,s=x[3],x[[0,1,2]],x[nf:]
            if s.min()-.5<=t<=s.max()+.5 and (oth.min()>s.max()+1 or oth.max()<s.min()-1): o.append((-abs(oth.mean()-t),k,t,oth.mean(),s.mean()))
        print("%4.1f-%4.1f "%(a,b)," ; ".join("%s %+.1f (others %+.1f, joined %+.1f)"%(k,t,m,s) for _,k,t,m,s in sorted(o)[:8]))
