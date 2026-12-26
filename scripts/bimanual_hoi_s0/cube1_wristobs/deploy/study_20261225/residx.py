# how much of its allowed room around the human reference does the policy use?  residual = command - (q_ref + squeeze), limit .25 rad per finger joint, 25 mm / 15 deg per wrist
import numpy as np,glob,os
W="/DATA/dexgym/wristobs/"; F=W+"tmp/flip/runs/"; z=np.load(W+"code/artifacts/cube_new1/deploy/new1_v_42000_low.npz",allow_pickle=True); q=z["q_ref"]+z["finger_squeeze"]; w=z["wrist_ref"]; n=[a+b for a in "LR" for b in ("thumb","index","middle","ring","little")]
print("squeeze largest deg",np.degrees(np.abs(z["finger_squeeze"]).max()).round(1),"| other keys",[k for k in z.files if "scale" in k or "ema" in k or "limit" in k],[z[k] for k in z.files if "scale" in k][:3])
R="20261225T131022 20261225T131221 20261225T131343 20261225T131457 20261225T131628 20261225T131755".split()
def rep(tag,C,room=1.):
    L0=.225*room if room>1 else .225
    C=np.stack(C); L=C.shape[1]; best=min(range(0,4),key=lambda s:np.abs(C[:,:,14:54]-q[np.arange(L).clip(0,704-s)+s]).mean()); fr=(np.arange(L)+best).clip(0,704)
    d=np.abs(C[:,:,14:54]-q[fr]); p=np.linalg.norm(C[:,:,:14].reshape(len(C),L,2,7)[...,:3]-w[fr][...,:3],axis=-1)*1000
    print(tag,"frame shift",best,"| finger residual deg median %.1f, 90 %% %.1f; joints beyond 90 %% of the room: %.0f %% of all; controls with at least one joint there: %.0f %%"%(np.degrees(np.median(d)),np.degrees(np.quantile(d,.9)),100*(d>L0).mean(),100*(d>L0).any(-1).mean()),"| wrist mm median",np.median(p,(0,1)).round(1),"90 %",np.quantile(p,.9,(0,1)).round(1))
    s=(d>L0).reshape(len(C),L,10,4).any(-1); print("   share of time at the limit per finger",{a:int(round(100*x)) for a,x in zip(n,s.mean((0,1)))}); print("   7.2-8.4 s",{a:int(round(100*x)) for a,x in zip(n,s[:,360:420].mean((0,1)))}); print("   3.6-5 s  ",{a:int(round(100*x)) for a,x in zip(n,s[:,180:250].mean((0,1)))})
rep("ROBOT fc_46000",[np.load(F+r+"/cmd.npy")[:700] for r in R])
a=np.abs(np.load(F+R[0]+"/action.npy")[:700]); print("raw action, first run: shape",a.shape,"|a|>1 share finger/wrist trans/rot",(a[:,:40]>1).mean().round(3),(a[:,40:]>1).mean().round(3))
import sys
for X in sys.argv[1:]:
    C=[]
    for f in sorted(glob.glob(W+f"code/artifacts/cube_new1/sim2sim/my_mjw_*/{X}__*/hands.npz"))[::6]:
        h=np.load(f)["hands"]
        if len(h)<700: continue
        p=np.load(os.path.dirname(f)+"/path.npy"); k=np.linspace(0,len(p)-1,len(h)+1).astype(int)[1:]; C.append(np.c_[p[k,1:15],h[:,:40]][:700])
    rep("SIM "+X,C,2. if X.startswith("k8") or X.startswith("k9") else 1.)
