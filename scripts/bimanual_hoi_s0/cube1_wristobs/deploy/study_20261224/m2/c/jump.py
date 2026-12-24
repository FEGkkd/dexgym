# action jump at the switch (control 290) on recorded robot observations, against the ordinary step from control to control
import sys; sys.path.insert(0,"/DATA/dexgym/wristobs/tmp/m2"); from lib import *; from q1 import own_filtered
from pathlib import Path
def bn(p,n=0):
    z=np.load(p); q="" ; m=z["norm_mean"]; s=z["norm_std"]; L=[(z[f"w{i}"],z[f"b{i}"]) for i in range(4)]
    def f(X,n=0):
        x=(X.astype(np.float32)-m)/s
        for i,(a,c) in enumerate(L):
            x=x@a.T+c
            if i<3: x=np.where(x>0,x,np.expm1(np.minimum(x,0)))
        return np.tanh(x)
    return f
N={n:bn(A+f"new1_{n}_low.npz") for n in ("s_39000","x_41000","v_42000","z_40000")}
S="163822 164134 164342 164458 164723 172811 173151 130614 130909 175227 175429".split(); sc=np.r_[np.full(40,np.degrees(.25)),np.full(6,20.),np.full(6,10.)]
for a,b in (("s_39000","x_41000"),("s_39000","v_42000"),("z_40000","v_42000"),("z_40000","x_41000")):
    d=[];st=[]
    for r in S:
        X=rec(r)["obs"][230:330]; u=own_filtered(N[a],X,0)*sc; w=own_filtered(N[b],X,0)*sc; d.append((w-u)[60]); st.append(np.abs(np.diff(u,axis=0))[40:80].max(0))
    d=np.abs(np.array(d)); st=np.array(st); g=lambda x,k: np.sqrt((x[:,k]**2).mean())
    print(a,"->",b,"jump rms: fingers %.1f deg (max %.1f), wrist shift %.1f mm (max %.1f), wrist turn %.1f deg (max %.1f) | largest single step of the first net nearby: fingers %.1f, shift %.1f, turn %.1f"%(g(d,slice(0,40)),d[:,:40].max(),g(d,slice(40,46)),d[:,40:46].max(),g(d,slice(46,52)),d[:,46:].max(),st[:,:40].max(),st[:,40:46].max(),st[:,46:].max()))
