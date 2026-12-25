# joints3.py: finger angles and commands of the robot against the exam runs of the same policy, by phase: which finger is somewhere else, and is it the command or the finger that differs?
import numpy as np,glob,json; from pathlib import Path; W="/DATA/dexgym/wristobs/"; F=Path(W+"tmp/flip/runs"); N="Lth Lin Lmi Lri Lli Rth Rin Rmi Rri Rli".split(); WIN=((2,4.8),(4.8,8),(8,10),(10,11.4),(11.4,13.8)); t=np.arange(714)/50
def rob(run,it):
    J=[];K=[]
    for m in sorted(F.glob("2026*/meta.json")):
        try: p=json.loads(m.read_text())["policy"]; ok=isinstance(p,dict) and p.get("run")==run and str(p.get("iteration"))==it and (np.load(m.parent/"stamps.npy")[:714,0]>0).sum()>700
        except Exception: ok=False
        if ok: J.append(np.load(m.parent/"joints.npy")[:714,14:54]); K.append(np.load(m.parent/"cmd.npy")[:714,14:54])
    return np.degrees(np.stack(J)),np.degrees(np.stack(K))
def sim(g):
    J=[];K=[]
    for f in sorted(glob.glob(W+"code/artifacts/cube_new1/sim2sim/"+g+"__*/hands.npz")):
        h=np.load(f)["hands"]
        if len(h)>=714: J.append(h[:714,40:80]); K.append(h[:714,:40])
    return np.degrees(np.stack(J)),np.degrees(np.stack(K))
R={}
for n,run,it,g in (("fc46","new1_fc","46000","s5_fc_46000/main_fc_46000"),("k8","new1_k8","22000","s5_k8_22000/main_k8_22000")):
    try: a,b=rob(run,it); c,d=sim(g)
    except Exception as e: print(n,e); continue
    print(n,"robot",a.shape,"sim",c.shape)
    for lo,hi in WIN:
        w=(t>=lo)&(t<hi); m=lambda x:np.median(x[:,w],1); dq=np.median(m(a),0)-np.median(m(c),0); dc=np.median(m(b),0)-np.median(m(d),0); s=np.std(m(c),0)+.7
        R[n,lo]=(dq,dc); o=[(abs(dq[j])/s[j],"%s%d angle %+.0f cmd %+.0f"%(N[j//4],j%4+1,dq[j],dc[j])) for j in range(40)]; o.sort(reverse=True); print("  %4.1f-%4.1f"%(lo,hi)," | ".join(x for v,x in o[:9] if v>1.5))
if ("fc46",2) in R and ("k8",2) in R:
    print("both policies the same way (angle robot minus sim, deg):")
    for lo,_ in WIN: A,B=R["fc46",lo][0],R["k8",lo][0]; print("  from %4.1f"%lo," ".join("%s%d %+.0f/%+.0f"%(N[j//4],j%4+1,A[j],B[j]) for j in range(40) if A[j]*B[j]>0 and min(abs(A[j]),abs(B[j]))>3))
