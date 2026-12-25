# right wrist joint 5 around the reversal at 4.5-5 s: what the policy asks for (wrist command through the joint table), what the controller sends, and how far the controller is behind the request; mean over hands
import numpy as np, glob, sys, os; import armexam as A, revproxy_lib as Q
for p in sys.argv[1:]:
    F=[f for f in sorted(glob.glob(A.B+f"my_mj*_*/{p}__*/arms.npy")) if os.path.getsize(f)>3e5][:32]; E,n=A.err(F); rq=[];cv=[];bk=[]
    for k,f in enumerate(F):
        a=np.load(f.replace("arms","path")); c=np.degrees(np.load(f)[:,11])[::5]; m=min(len(a),len(Q.P)-10,len(c)); x=a[:m,1:15].reshape(-1,2,7); fr=np.minimum(np.arange(m)+9,len(Q.P)-1); r=np.einsum("nsjk,nsk->nsj",Q.P[fr],Q.tw(x)).reshape(m,14)[:,11]*48.6; rq.append(r[:300]); cv.append((np.gradient(c)*50)[:300]); s=np.cumsum(r)*.02-c[:m]; bk.append((s-np.median(s[200:300]))[:300])
    t=slice(212,250,3); print("%-9s t"%p," ".join("%5.2f"%(i*.02) for i in range(212,250,3))); print("   request deg/s"," ".join("%5.0f"%v for v in np.mean(rq,0)[t])); print("   sent deg/s   "," ".join("%5.0f"%v for v in np.mean(cv,0)[t])); print("   model error  "," ".join("%5.1f"%v for v in E[:,212*5:250*5:15,11].mean(0)))
