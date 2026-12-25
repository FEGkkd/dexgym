# short7.py make | sum: chris 2026-12-25 19:30: k8_22000 failed the third turn in 2 of 9 robot runs, the exam hands show 0 of 47.  Which hand shows it (and not for fc46, 0 of 6)?
import sys,json,copy,glob,os,numpy as np
RR=((1,2),(1,3),(1,4)); LL=((0,1),(0,2),(0,3)); V=dict(r6=(RR,-6,1),l6=(LL,-6,1),b6=(RR+LL,-6,1),li8=(((0,1),),-8,1),f7=((),0,.7)); P=("k8_22000","fc_46000"); HAVE={("r6","fc_46000"),("l6","fc_46000"),("b6","fc_46000")}
def FR(k,m): k["mu"]*=m; k["by_name"]={a:[c[0]*m,c[1]] for a,c in k["by_name"].items()}
if sys.argv[1]=="make":
    sys.path.insert(0,"/DATA/dexgym/wristobs/tmp/ruler"); import eki_mjn as M
    h=dict(np.load(M.W+"mjs_hands.npz")); O=[]; b=np.tile([1,0,1,1],10)
    for p in P:
        for j in M.cases(h,[p],range(24)):
            j["seed"]+=3000; i=j["name"].split("__")[1]; q=np.array(j["zero"],float) if np.ndim(j.get("zero")) else float(j.get("zero") or 0)*b
            for v,(F,d,mu) in V.items():
                if (v,p) in HAVE: continue
                k=copy.deepcopy(j); r=q.copy(); k["name"]=f"{v}_{p}__{i}"
                for s,f in F: r[20*s+4*f:20*s+4*f+4]+=d*np.array([1,0,1,1])
                k["zero"]=r.tolist(); FR(k,mu); O.append(k)
    json.dump(O,open("/DATA/dexgym/wristobs/tmp/why/short7.json","w")); print(len(O))
else:
    os.chdir("/DATA/dexgym/wristobs/tmp/m2"); src=open('deep46c.py').read(); exec(src[:src.index('with Pool')])
    def one(f):
        x=sim(f)
        if x is None: return None
        a=np.linalg.norm(x[0][:,3:],axis=1); return float(a[205:235].max()),float(a[240:300].max()),float(a[545:640].max())
    B="/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/"
    with Pool(8) as p:
        for v in ["base"]+list(V):
            for q in P:
                fs=sorted(glob.glob(B+(f"my_mjs_{q}/{q}__*/hands.npz" if v=="base" else ('short6/' if (v,q) in HAVE else 'short7/')+f"{v}_{q}__*/hands.npz")))[:24 if v!="base" else 47]; r=p.map(one,fs); o=np.array([x for x in r if x is not None]) 
                if len(o): print("%-5s %-9s runs %2d finished %2d | 4.1-4.7 s median %2.0f, >18 deg %3.0f %% | 4.8-6 s median %2.0f | 10.9-12.8 s median %2.0f, >25 deg %3.0f %%, max %2.0f"%(v,q,len(fs),len(o),np.median(o[:,0]),100*(o[:,0]>18).mean(),np.median(o[:,1]),np.median(o[:,2]),100*(o[:,2]>25).mean(),o[:,2].max()))
    print("robot k8: third turn 23 11 10 32 29 11 107 104 17 | fc46: 32 27 19 33 20 22, third turn < 23 in all six")
