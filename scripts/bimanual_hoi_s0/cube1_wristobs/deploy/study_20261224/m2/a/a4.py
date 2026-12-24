# is the left arm more at its limit on the robot because it lags more or because it is commanded faster? wrist command speed, implied lag (behind / command speed), policy wrist correction; and joints concerned
import sys; sys.path.insert(0,"/DATA/dexgym/wristobs/tmp/why"); from lib import *; import glob
Wd=[(2,4),(4,5.8),(5.8,7),(7,8),(8,8.8),(8.8,9.5),(9.5,10.2),(10.2,11),(11,12)]; S=W+"code/artifacts/cube_new1/sim2sim/"
def sp(c):   # deg/s of the commanded wrist rotation over 100 ms
    q=R.from_quat(c[:,3:]); v=np.zeros(len(c)); v[5:]=np.degrees((q[5:]*q[:-5].inv()).magnitude())/.1; return v
def corr(c,ref): n=len(c); g=np.minimum(np.maximum(np.arange(n)-9,0),704); return np.degrees((R.from_quat(c[:,3:])*R.from_quat(ref[g,3:]).inv()).as_rotvec())
def robot(r):
    o=rec(r); q=np.degrees(o["joints"][:,:14]); return [(o["cmd"][:,7*h:7*h+7],o["wrist"][:,h]) for h in (0,1)],q
def sim(d):
    a=np.load(d+"/arms.npy"); p=np.load(d+"/path.npy"); n=min(len(p),len(a)//5); q=np.degrees(a[4::5,14:28])[:n]; c=p[:n,1:15].reshape(n,2,7); w=p[:n,15:29].reshape(n,2,7)
    # path is in the reference frame as in the records
    return [(c[:,h],w[:,h]) for h in (0,1)],q
def show(lab,D):
    for h,H in ((0,"L"),(1,"R")):
        A=[];B=[];K=[];JV=[]
        for a,b in Wd:
            i,j=int(50*a),int(50*b); D_=[x for x in D if len(x[1])>=j]
            v=[sp(x[0][h][0])[i:j].mean() for x in D_]; e=[np.degrees((R.from_quat(x[0][h][0][i:j,3:])*R.from_quat(x[0][h][1][i:j,3:]).inv()).magnitude()).mean() for x in D_]
            k=[np.linalg.norm(corr(x[0][h][0],wref[:,h])[i:j],axis=1).mean() for x in D_]
            jv=np.mean([np.abs((x[1][i:j,7*h:7*h+7]-x[1][i-5:j-5,7*h:7*h+7])/.1).mean(0) for x in D_],0)
            A.append("%3.0f"%np.mean(v)); B.append("%3.0f"%(1e3*np.mean(e)/np.mean(v))); K.append("%4.1f"%np.mean(k)); JV.append("%2.0f/%2.0f/%2.0f"%tuple(jv[4:]))
        print(lab.ljust(12),H,"cmd deg/s "," ".join(x.rjust(9) for x in A)); print(" "*14,"lag ms    "," ".join(x.rjust(9) for x in B)); print(" "*14,"corr deg  "," ".join(x.rjust(9) for x in K)); print(" "*14,"q5-7 deg/s"," ".join(x.rjust(9) for x in JV))
print(" "*25," ".join(("%.1f-%.1f"%w).rjust(9) for w in Wd)); v=[sp(np.c_[np.zeros((705,3)),wref[:,h,3:]]) for h in (0,1)]
for h in (0,1): print("reference","LR"[h],"deg/s".rjust(13)," ".join(("%.0f"%v[h][int(50*a)-9:int(50*b)-9].mean()).rjust(9) for a,b in Wd))
show("robot s39",[robot(r) for r in "130614 130909 175227 175429 175638".split()]); show("robot h1",[robot(r) for r in "163822 164134 164342 164458 164723 172811 173151".split()])
for g,l in (("e_new1_s_39000_x1_32","sim s39"),("e_new1_h1_41000_x1_32","sim h1")): show(l,[sim(d) for d in sorted(glob.glob(S+g+"/*/")) if len(np.load(d+"/path.npy"))>250])
