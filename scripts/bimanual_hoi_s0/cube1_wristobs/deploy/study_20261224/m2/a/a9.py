# where do the real runs lie against the wide draws of simulated robots flown by the same policy? features: finger load 40, finger command - reference 40, wrist command - reference 12, block error 6; windows of 0.4 s
import sys,numpy as np; sys.path.insert(0,"/DATA/dexgym/wristobs/tmp/why"); sys.path.insert(0,"."); from lib import *; from q4 import blk; from a7 import load,out,logit
Wm=WR[:3,:3]; NAMES=["load "+j for j in J]+["cmd "+j for j in J]+[f"wrist {h}{x}" for h in "LR" for x in ("x","y","z","rx","ry","rz")]+["block x","block y","block z","block rx","block ry","block rz"]
def feats(cw,cf,qf,ob,g):   # (..., T, *) at controls with goal frame g
    s=cf.shape[:-1]; F=[np.degrees(cf-qf),np.degrees(cf-qref[g])]
    for h in (0,1):
        F.append(1e3*(cw[...,7*h:7*h+3]-wref[g,h,:3])@Wm.T); a=R.from_quat(cw[...,7*h+3:7*h+7].reshape(-1,4)); b=R.from_quat(np.broadcast_to(wref[g,h,3:],s+(4,)).reshape(-1,4)); F.append(np.degrees((a*b.inv()).as_rotvec()).reshape(s+(3,))@Wm.T)
    F.append(1e3*(ob[...,:3]-oref[g,:3])@Wm.T); F.append(np.degrees((R.from_quat(np.broadcast_to(oref[g,3:7],s+(4,)).reshape(-1,4)).inv()*R.from_quat(ob[...,3:7].reshape(-1,4))).as_rotvec()).reshape(s+(3,))); return np.concatenate(F,-1)
k=np.arange(143)*5+4; g=np.minimum(np.maximum(k-9,0),704)
def simf(f,p):
    z=np.load(f)["z"][p][:,:142].astype(np.float64); n=z.shape[1]; bad=~np.isfinite(z).all(-1); z[bad]=0; z[bad,4]=1; q=z[...,1:]
    for i in (3,10,17,24,108+3-1): pass
    for i in (3,10): q[bad,i+3]=1
    q[bad,111+3-1]=1; f_=np.load(f); ob=q[...,108:115].copy(); ob[...,:3]+=f_["pose_mm"][:,None]/1000; ob[...,3:]=(R.from_rotvec(np.radians(np.repeat(f_["pose_deg"][:,None],n,1)).reshape(-1,3))*R.from_quat(ob[...,3:].reshape(-1,4))).as_quat().reshape(ob[...,3:].shape)   # the pose as measured, like the robot's
    X=feats(q[...,:14],q[...,28:68],q[...,68:108],ob,g[:n]); X[bad]=np.nan; return X
def mjf(d,K_):   # a MuJoCo exam run in the same form as a robot record; None when lost early
    h=np.load(d+"hands.npz"); p=np.load(d+"path.npy"); N=min(len(p),len(h["hands"])); ze=np.radians(K_["zero_deg"]); sh=1e-3*np.array(K_["hands_mm"])@WR[:3,:3]; i=k[k+1<N][:142]
    cw=p[i,1:15].copy(); cw[:,:3]+=sh[0]; cw[:,7:10]+=sh[1]; return feats(cw,h["hands"][i,:40]+ze,h["hands"][i,40:]+ze,h["cube"][i],g[:len(i)])
def robf(r):
    o=rec(r); b,ok=blk(o); N=len(o["cmd"]); i=k[k+1<N]; i=i[:142]; K_=o["meta"]["config"]["correction"]; ze=np.radians(K_["zero_deg"]); sh=1e-3*np.array(K_["hands_mm"])@WR[:3,:3]; cw=o["cmd"][i,:14].copy(); cw[:,:3]+=sh[0]; cw[:,7:10]+=sh[1]   # back to what the policy asked for
    return feats(cw,o["cmd"][i,14:]+ze,o["joints"][i+1,14:]+ze,b[i+1],g[:len(i)])
def win(X,t0,t1): 
    import warnings; warnings.simplefilter("ignore"); return np.nanmean(X[...,int(t0*10):int(t1*10),:],-2)
if __name__=="__main__":
    ALL="130614 130909 175227 175429 175638 163822 164134 164342 164458 164723 172811 173151".split(); R_={r:robf(r) for r in ALL}
    X=simf(sys.argv[1],0); print("simulated robots",len(X))
    for a in np.arange(.4,9.3,.6):
        b=a+.6; S=win(X,a,b); S=S[np.isfinite(S).all(1)]; rs=ALL if b<=5.8 else ALL[:5]; Y=np.array([win(R_[r],a,b) for r in rs if len(R_[r])>=int(b*10)]); m,s=S.mean(0),np.maximum(S.std(0),.4); z=(Y-m)/s; zm=z.mean(0); cons=np.abs(z).min(0)*(np.sign(z).min(0)==np.sign(z).max(0)); cons[[40+j for j in range(40) if j%4==1]]=0; o=np.argsort(-cons)[:9]
        # share of simulated robots farther out than the mean of the real runs, whitened over all features
        print("%.1f-%.1f n%d"%(a,b,len(Y))," ; ".join("%s %+.1f vs %+.1f (%.1f sd)"%(NAMES[i],Y[:,i].mean(),m[i],zm[i]) for i in o))
