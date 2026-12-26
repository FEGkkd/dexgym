# final numbers: exact tests, and whether the simulated late losses look like the robot's (long axis behind +, block high)
import sys; sys.path.insert(0,"."); from a12 import *; sys.path.insert(0,W+"tmp/why"); from whysum import one; from math import comb; import os
def fisher(a,n,b,m): k=a+b; N=n+m; P=lambda x: comb(n,x)*comb(m,k-x)/comb(N,k); p=P(a); return sum(P(x) for x in range(max(0,k-m),min(n,k)+1) if P(x)<=p*(1+1e-9))
def runs(gs,v):
    D={}
    for g in gs:
        for d in sorted(glob.glob(S_+g+"/"+v+"__*/")): o=one(np.load(d+"hands.npz")); D[g+d.split("__")[-1]]=(o,mjf(d,K_))
    return D
iz,ih=NAMES.index("block rz"),NAMES.index("block z")
for lab,gs,vs in (("cap 22",["mv_22_72","mv_22_76"],("s39_v22","h1_v22","x41_v22")),("fitted m1",["mm_m1_56","mm_m1_60"],("s39_m1","h1_m1","x41_m1"))):
    Q=[runs(gs,v) for v in vs]; ok=[{k:bool(o["ok"]) for k,(o,_) in q.items()} for q in Q]; late=[{k:(not o["ok"]) and o["n"]>=475 for k,(o,_) in q.items()} for q in Q]; past=[{k:o["ok"] or o["n"]>=475 for k,(o,_) in q.items()} for q in Q]; f=[sum((not o["ok"]) and o["n"]<290 for o,_ in q.values()) for q in Q]
    a,b=sum(ok[0].values()),sum(ok[1].values()); n,m=len(ok[0]),len(ok[1]); la,lb,pa,pb=sum(late[0].values()),sum(late[1].values()),sum(past[0].values()),sum(past[1].values()); K=[k for k in ok[0] if k in ok[1]]
    print(lab,"finished s39 %d/%d h1 %d/%d x41 %d/%d, p(s39,h1)=%.2f | late s39 %d/%d h1 %d/%d p=%.2f | same robots: only s39 fails %d, only h1 fails %d | first turn lost s39 %d h1 %d x41 %d"%(a,n,b,m,sum(ok[2].values()),len(ok[2]),fisher(a,n,b,m),la,pa,lb,pb,fisher(la,pa,lb,pb),sum(ok[1][k] and not ok[0][k] for k in K),sum(ok[0][k] and not ok[1][k] for k in K),*f))
    for v,q,l in zip(vs[:2],Q,late):
        for k in q:
            if l[k]: x=q[k][1]; g=lambda t,i: "%+.0f"%x[t,i] if t<len(x) else "."; print("   ",v,k[-12:],"end s %.1f"%(q[k][0]["n"]/50),"long axis deg at 10.5 10.9 11.7 12.3:",*[g(t,iz) for t in (104,108,116,122)],"| height mm:",*[g(t,ih) for t in (104,108,116,122)])
print("robot: long axis +3 +26 +29 +62, height +19 +9 +11 +15 (medians)"); print("x41 first turn 8/32 against 2/32 in the plain exam p=%.2f ; s39 17/32 against 31/32 p=%.1g ; h1 22/32 against 26/32 p=%.2f"%(fisher(8,32,2,32),fisher(17,32,31,32),fisher(22,32,26,32)))
