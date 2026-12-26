# (1) baseline and wide draws: is the right middle finger unloaded in the simulated late losses of s39000, as on the robot? (2) lag at 5.5-6 s against the draws
import sys,numpy as np; sys.path.insert(0,"/DATA/dexgym/wristobs/tmp/why"); sys.path.insert(0,"."); from lib import *; from a7 import load,out
def ld(f):   # load per joint (deg): command of control k minus angle read after it; index i = control 5i+4
    z=np.load(f)["z"]; return np.degrees(z[...,29:69].astype(np.float32)-z[...,69:109].astype(np.float32)),np.degrees(z[...,29:69].astype(np.float32)),z[...,0]
def rl(r): o=rec(r); c=np.degrees(o["cmd"][:,14:]); q=np.degrees(o["joints"][:,14:]); return (c[:-1]-q[1:])[4::5],c[4::5]
if __name__=="__main__":
    FAIL=["130614","130909","175227"]; OK="163822 164134 164342 164458 164723 172811 173151".split(); RL={r:rl(r) for r in FAIL+["175429"]+OK}
    for f in sys.argv[1:]:
        L,C_,E=ld(f); G,A,N=load([f]); late,_=out(G,A); a=late[0]&G[1]; b=G[0]&G[1]; print(f,"s39 late loss & h1 ok",a.sum(),"both ok",b.sum())
        print("load deg, thumb1+3 and middle1+3 of the right hand:   sim s39 lost | sim s39 same robots, h1 | sim s39 ok || robot s39 lost (3) | 175429 | robot h1")
        for t0,t1 in ((9.3,9.7),(9.7,10.1),(10.4,10.8),(10.8,11.2)):
            i=slice(int(t0*10),int(t1*10)); g=lambda X,j: np.nanmean(X[...,i,j]); s=[]
            for nm,j in (("thumb",[20,22]),("index",[24,26]),("middle",[28,30]),("middle cmd",None)):
                pick=(lambda X,Y,m: np.nanmean(X[m][:,i][...,j])) if j else (lambda X,Y,m: np.nanmean(Y[m][:,i][...,[28,30]])); rb=lambda rs: np.mean([(RL[r][0][i][:,j] if j else RL[r][1][i][:,[28,30]]).mean() for r in rs])
                s.append("%s %.1f|%.1f|%.1f || %.1f|%.1f|%.1f"%(nm,pick(L[0],C_[0],a),pick(L[1],C_[1],a),pick(L[0],C_[0],b),rb(FAIL),rb(["175429"]),rb(OK)))
            print("  %.1f-%.1f  "%(t0,t1),"   ".join(s))
        lag=(np.nanmax(E[0][:,54:61],1)>35); on=~np.isnan(E[0][:,60]); z=N["zero Rmid"]; print("  behind > 35 deg at 5.5-6.1 s:",(lag&on).sum(),"of",on.sum(),"| by zero of the right middle, quarters:",[f"{100*(lag&on)[(z>=l)&(z<=h)].mean():.0f}%" for l,h in zip(np.percentile(z,[0,25,50,75]),np.percentile(z,[25,50,75,100]))])
        K=[k for k in N if k.split()[0] in("zero","strength","friction","hand","pose_mm","pose_deg")]; X=np.array([N[k] for k in K]).T; x=X[on]; y=lag[on].astype(float); c=((x-x.mean(0))/x.std(0)*(y-y.mean())[:,None]).mean(0)/y.std(); o=np.argsort(-abs(c))[:8]; print("  correlation of that lag with the draws:"," ".join("%s %+.2f"%(K[i],c[i]) for i in o))
