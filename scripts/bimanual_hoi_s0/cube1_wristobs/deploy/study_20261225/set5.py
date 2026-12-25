# [TAG=s7 SEED=0] set5.py make NAME | sum NAME...: the fixed exam set, third edition of 2026-12-26 02:25: main = the 48 hands sa2_hands.npz of the sim-align thread, fitted again without "stick" (error on kept-out robot runs 6.4 deg, sa1 6.75); the other groups as in the second.
# Second edition of 01:40, TAG=s6...: main = sa1_hands.npz (first edition, TAG=s5..., kept as it was: the fingers there answer about 28 ms later than on the robot).
# New since the second: main = hands of the sim-align thread (scripts/bimanual_hoi_s0/sim_align: right finger delay, joint friction 1.64 x the table, turn of the hands on the arms); all other groups with the right finger delay (hlag .0095 instead of .035).
# Their "stick" (a finger that hardly touches still drags the block) is NOT used: it lifts the friction at a light touch above the 0.3 to 0.5 chris measured, and the exam does not come nearer to the robot with it.
# First edition, 2026-12-25 (chris 20:05: from zero; must reach and beat the best robot policy, fc_46000, in the tests; all at the original speed).
# main  hands fitted with slipping as an unknown to 32 robot runs of five policies (msx_hands.npz), slipping on faces and edges as fitted
# slip  32 old hands with harder slipping: every finger twice a second for 0.1-0.4 s, friction x 0.1-0.4 (closest to the robot in coverage.py)
# old   the 47 hands of 2026-12-25 17:36, no slipping   | wide  32 hands with wide spread (mjw)
# slick 24 old hands, all friction x 0.7                 | short 24 old hands, middle to little finger and left index 6 deg short
# the second exam of the bar (bar3.py, point 3): TAG=s7b SEED=50000, same hands, new noise
import sys,json,copy,glob,os,numpy as np; W="/DATA/dexgym/wristobs/"; GROUPS=("main","slip","old","wide","slick","short")
if sys.argv[1]=="make":
    sys.path.insert(0,W+"tmp/ruler"); import eki_mjn as M,eki_mjs as S; p=sys.argv[2]; TAGN=os.environ.get("TAG","s7"); MORE=int(os.environ.get("SEED","0")); O=[]; b=np.tile([1,0,1,1],10)
    def add(t,L):
        for k in L: k["name"]=f"{t}_{p}__"+k["name"].split("__")[1]; O.append(k)
    H=lambda n: dict(np.load(M.W+n+"_hands.npz")); OLD=TAGN.startswith("s5"); h=H({"s5":"msx","s6":"sa1"}.get(TAGN[:2],"sa2")); L=S.cases(h,[p],range(len(h["hard"])))
    if not OLD:
        for i,j in enumerate(L): x=round(float(h["lag_s"][i]),4); j.update(hlag=[x,x],turn=np.round(h["turn_fit"][i].astype(float),2).tolist(),tors=[round(float(h["tors"][i]),5),round(float(h["roll"][i]),5)])
    for j in L: j["seed"]+=6000+MORE
    add("main",L)
    for t,n,N in (("slip","mjs",32),("old","mjs",47),("wide","mjw",32),("slick","mjs",24),("short","mjs",24)):
        L=M.cases(H(n),[p],range(N))
        for j in L:
            j["seed"]+=3000+MORE
            if not OLD: j["hlag"]=[.0095,.0095]
            if t=="slip": j["slips"]=[2,.1,.4,.1,.4]
            if t=="slick": j["mu"]*=.7; j["by_name"]={a:[c[0]*.7,c[1]] for a,c in j["by_name"].items()}
            if t=="short":
                q=np.array(j["zero"],float) if np.ndim(j.get("zero")) else float(j.get("zero") or 0)*b
                for s,f in ((1,2),(1,3),(1,4),(0,1),(0,2),(0,3)): q[20*s+4*f:20*s+4*f+4]+=-6*np.array([1,0,1,1])
                j["zero"]=q.tolist()
        add(t,L)
    json.dump(O,open(W+f"tmp/why/{TAGN}_{p}.json","w")); print(len(O))
else:
    src=open(W+"tmp/m2/track.py").read(); exec(src[:src.index("if __name__")]); import armexam as AX; TAGN=os.environ.get("TAG","s7"); EX="/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/"
    with Pool(8) as P:
        for p in sys.argv[2:]:
            tot=[0,0,0]; line=[]; ew=[]
            for t in GROUPS:
                fs=sorted(glob.glob(EX+f"{TAGN}_{p}/{t}_{p}__*/hands.npz")); X=[x for x in P.map(one,[(f,False) for f in fs]) if x is not None]; n=len(fs)
                if not n: continue
                E=np.stack([x[0] for x in X]) if X else np.zeros((0,714)); o=np.arange(E.shape[1])/50; w=lambda a,b:np.nanmax(E[:,(o>=a)&(o<b)],1) if len(E) else np.zeros(0); m=w(2,14.5); c=int((m<30).sum()); tot=[tot[0]+len(X),tot[1]+c,tot[2]+n]; F=[f.replace("hands.npz","arms.npy") for f in fs]; F=[f for f in F if os.path.getsize(f)>1e5]; e,k=AX.err(F); a=e.max(2).max(1)
                line.append("%s %d/%d clean %d mean %.1f 2nd>18 %.0f%% 3rd>25 %.0f%% arm %.1f"%(t,len(X),n,c,np.nanmean(E[:,100:]) if len(E) else 0,100*(w(4,5)>18).mean() if len(E) else 0,100*(w(10.9,12.8)>25).mean() if len(E) else 0,np.percentile(a,90)))
            print("%-10s ALL kept %d clean %d of %d | "%(p,*tot)+" | ".join(line),flush=True)
