# a18.py T GROUP...: simulated block under the robot's own commands against the recorded block after it was let go at control T: rotation apart (deg), long-axis error of both against the reference
import sys; sys.path.insert(0,"."); from a9 import *; import glob; from collections import defaultdict
T=int(sys.argv[1]); S_=W+"code/artifacts/cube_new1/sim2sim/"; V=defaultdict(dict); ds=(15,30,45,60,80)
for g_ in sys.argv[2:]:
    for d in sorted(glob.glob(S_+g_+"/*/hands.npz")):
        n=d.split("/")[-2]; V[n.split("__")[0]][n[-1]]=np.load(d)["cube"]
def ax(c,i): g=min(max(i-9-2,0),704); return np.degrees((R.from_quat(oref[g,3:7]).inv()*R.from_quat(c[3:7])).as_rotvec())
rec_={l:np.load(f"rep/{l}_cube.npy") for l in "GHUVLPXY"}
print("condition: rotation between simulated and real block at +0.3 0.6 0.9 1.2 1.6 s, mean over failed runs GHUV | joined runs LPXY || long-axis error at those times, sim F / real F | sim J / real J || height sim-real mm F | J")
for n,X in V.items():
    o=[]
    for grp in ("GHUV","LPXY"):
        A=[];Bs=[];Br=[];Hz=[]
        for dt in ds:
            a=[];bs=[];br=[];hz=[]
            for l in grp:
                if l not in X or len(X[l])<=T+dt or len(rec_[l])<=T+dt+2: continue
                s=X[l][T+dt]; q=rec_[l][T+dt+2]; a.append(np.degrees((R.from_quat(s[3:7]).inv()*R.from_quat(q[3:7])).magnitude())); bs.append(ax(s,T+dt)[2]); br.append(ax(q,T+dt)[2]); hz.append(1e3*(s[2]-q[2]))
            A.append("%2.0f"%np.mean(a) if a else "-"); Bs.append("%+.0f"%np.mean(bs) if bs else "-"); Br.append("%+.0f"%np.mean(br) if br else "-"); Hz.append("%+.0f"%np.mean(hz) if hz else "-")
        o.append((" ".join(A)," ".join(Bs)," ".join(Br)," ".join(Hz)))
    print("%-8s"%n,o[0][0],"|",o[1][0],"||",o[0][1],"/",o[0][2],"|",o[1][1],"/",o[1][2],"||",o[0][3],"|",o[1][3])
