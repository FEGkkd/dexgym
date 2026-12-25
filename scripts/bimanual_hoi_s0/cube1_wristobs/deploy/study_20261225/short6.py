# short6.py make | sum: which weaker simulated hand shows what the from-zero policy k6 did on the robot (18:35-18:39) and fc46 did not? 24 of the exam hands mjs per variant
# variants: r6 right middle/ring/little reach 6 deg less; l6 left index/middle/ring reach 6 deg less; b6 both; b9 both 9 deg
import sys,json,copy,glob,os,numpy as np
V=dict(r6=(((1,2),(1,3),(1,4)),-6),l6=(((0,1),(0,2),(0,3)),-6),b6=(((1,2),(1,3),(1,4),(0,1),(0,2),(0,3)),-6),b9=(((1,2),(1,3),(1,4),(0,1),(0,2),(0,3)),-9)); P=("k6_20000","fc_46000")
if sys.argv[1]=="make":
    sys.path.insert(0,"/DATA/dexgym/wristobs/tmp/ruler"); import eki_mjn as M
    h=dict(np.load(M.W+"mjs_hands.npz")); O=[]; b=np.tile([1,0,1,1],10)
    for p in P:
        for j in M.cases(h,[p],range(24)):
            j["seed"]+=3000; i=j["name"].split("__")[1]; q=np.array(j["zero"],float) if np.ndim(j.get("zero")) else float(j.get("zero") or 0)*b
            for v,(F,d) in V.items():
                k=copy.deepcopy(j); r=q.copy(); k["name"]=f"{v}_{p}__{i}"
                for s,f in F: r[20*s+4*f:20*s+4*f+4]+=d*np.array([1,0,1,1])
                k["zero"]=r.tolist(); O.append(k)
    json.dump(O,open("/DATA/dexgym/wristobs/tmp/why/short6.json","w")); print(len(O))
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
                fs=sorted(glob.glob(B+(f"my_mjs_{q}/{q}__*/hands.npz" if v=="base" else f"short6/{v}_{q}__*/hands.npz")))[:24 if v!="base" else 47]; r=p.map(one,fs); o=np.array([x for x in r if x is not None]) 
                if len(o): print("%-5s %-9s runs %2d finished %2d | 4.1-4.7 s median %2.0f, >18 deg %3.0f %% | 4.8-6 s median %2.0f | 10.9-12.8 s median %2.0f, >25 deg %3.0f %%, max %2.0f"%(v,q,len(fs),len(o),np.median(o[:,0]),100*(o[:,0]>18).mean(),np.median(o[:,1]),np.median(o[:,2]),100*(o[:,2]>25).mean(),o[:,2].max()))
    print("robot k6: 4.1-4.7 s 32 31 33 (27), third turn 43 15 38 | fc46: 32 27 19 33 20 22, third turn < 23 in all six")
