# time the arms run at the joint speed limit (> 46 deg/s over 100 ms) and wrist behind its command: robot records against the MuJoCo exams, same measure (budget2.py)
import sys; sys.path.insert(0,"/DATA/dexgym/wristobs/tmp/why"); from lib import *; import glob
Wd=[(2,4),(4,5.8),(5.8,7),(7,8),(8,8.8),(8.8,9.5),(9.5,10.2),(10.2,11),(11,12),(12,14)]; S=W+"code/artifacts/cube_new1/sim2sim/"
ang=lambda a,b: np.degrees((R.from_quat(a)*R.from_quat(b).inv()).magnitude())
def robot(r):
    o=rec(r); q=np.degrees(o["joints"][:,:14]); t=o["stamps"][:,1:3].astype(float)*1e-9; n=len(q); v=np.zeros((n,14))
    for h in (0,1):
        dt=t[5:,h]-t[:-5,h]; dt=np.where(dt<.06,np.nan,dt); v[5:,7*h:7*h+7]=np.nan_to_num((q[5:,7*h:7*h+7]-q[:-5,7*h:7*h+7])/dt[:,None])
    return v,np.array([ang(o["cmd"][:,7*h+3:7*h+7],o["wrist"][:,h,3:]) for h in (0,1)]).T,np.array([1e3*np.linalg.norm(o["cmd"][:,7*h:7*h+3]-o["wrist"][:,h,:3],axis=1) for h in (0,1)]).T
def sim(d):
    a=np.load(d+"/arms.npy"); p=np.load(d+"/path.npy"); n=min(len(p),len(a)//5); q=np.degrees(a[4::5,14:28])[:n]; v=np.zeros((n,14)); v[5:]=(q[5:]-q[:-5])/.1; c=p[:n,1:15].reshape(n,2,7); w=p[:n,15:29].reshape(n,2,7)
    return v,np.array([ang(c[:,h,3:],w[:,h,3:]) for h in (0,1)]).T,np.array([1e3*np.linalg.norm(c[:,h,:3]-w[:,h,:3],axis=1) for h in (0,1)]).T
def show(lab,D):
    for h,H in ((0,"L"),(1,"R")):
        A=[];B=[];C_=[]
        for a,b in Wd:
            i,j=int(50*a),int(50*b); x=[100*(np.abs(v[i:j,7*h:7*h+7])>46).any(1).mean() for v,e,m in D if len(v)>=j]; y=[e[i:j,h].mean() for v,e,m in D if len(v)>=j]; z=[m[i:j,h].mean() for v,e,m in D if len(v)>=j]
            A.append("%3.0f (%2.0f-%2.0f)"%(np.mean(x),np.percentile(x,10),np.percentile(x,90)) if x else "-"); B.append("%4.1f"%np.mean(y) if y else "-"); C_.append("%4.1f"%np.mean(z) if z else "-")
        print(lab.ljust(20),H,"n%2d"%len(D),"limit %:"," ".join(x.rjust(11) for x in A)); print(" "*23,"behind deg / mm:"," ".join((x+"/"+y).rjust(11) for x,y in zip(B,C_)))
print(" "*31," ".join(("%.1f-%.1f"%w).rjust(11) for w in Wd))
show("robot s39000",[robot(r) for r in "130614 130909 175227 175429 175638".split()]); show("robot h1",[robot(r) for r in "163822 164134 164342 164458 164723 172811 173151".split()])
for g in "e_new1_s_39000_x1_32 e_new1_s_39000_x0.7_32 e_new1_h1_41000_x1_32 e_new1_h1_41000_x0.7_32".split():
    D=[sim(d) for d in sorted(glob.glob(S+g+"/*/")) if len(np.load(d+"/path.npy"))>250]; show("sim "+g[7:-3],D)
