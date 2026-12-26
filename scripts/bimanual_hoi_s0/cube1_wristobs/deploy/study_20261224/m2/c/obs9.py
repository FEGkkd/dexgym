# all networks on the same recorded robot observations: right wrist height in the first turn, and how near each one is to x41000 (against s39000) in the second half
import sys; sys.path.insert(0,'/DATA/dexgym/wristobs/tmp/m2'); import torch,re
from lib import *; from q1 import own_filtered
RU=Path(W+'code/artifacts/cube_new1/runs')
def tnet(name):
    r,i=name.rsplit('_',1); s=torch.load(RU/f'new1_{r}'/f'checkpoint_{i}.actor.pt',map_location='cpu',weights_only=False)['actor_state_dict']; k=[x for x in s if x.startswith('net.')]; w=[s[x].numpy() for x in k]; mean=s['norm.mean'].numpy(); std=None
    v=s['norm.var'].numpy(); return w,mean,v
def make(name):
    w,mean,var=tnet(name); b=np.load(A+'new1_s_39000_low.npz'); 
    if not hasattr(make,'std'):
        w0,m0,v0=tnet('s_39000'); c=[(n,f(v0)) for n,f in (('sqrt(var+1e-8)',lambda v:np.sqrt(v+1e-8)),('sqrt(var+1e-5)',lambda v:np.sqrt(v+1e-5)),('clip',lambda v:np.sqrt(np.maximum(v,1e-4))),('sqrt',lambda v:np.sqrt(v)),('sqrt+.01',lambda v:np.sqrt(v)+1e-2),('sqrt(var+1e-4)',lambda v:np.sqrt(v+1e-4)),('sqrt(var+.01)',lambda v:np.sqrt(v+1e-2)),('sqrt+eps',lambda v:np.sqrt(v)+1e-5),('clamp1e-2',lambda v:np.maximum(np.sqrt(v),1e-2)))]
        e=[(np.abs(x/b['norm_std']-1).max(),n) for n,x in c]; print('norm std rule',sorted(e)[0]); make.rule=dict(c); make.std=sorted(e)[0][1]; make.f={'sqrt(var+1e-8)':lambda v:np.sqrt(v+1e-8),'sqrt(var+1e-5)':lambda v:np.sqrt(v+1e-5),'clip':lambda v:np.sqrt(np.maximum(v,1e-4)),'sqrt':lambda v:np.sqrt(v),'sqrt+.01':lambda v:np.sqrt(v)+1e-2,'sqrt(var+1e-4)':lambda v:np.sqrt(v+1e-4),'sqrt(var+.01)':lambda v:np.sqrt(v+1e-2),'sqrt+eps':lambda v:np.sqrt(v)+1e-5,'clamp1e-2':lambda v:np.maximum(np.sqrt(v),1e-2)}[make.std]
    s=make.f(var).astype(np.float32); m=mean.astype(np.float32); L=[(w[2*i].astype(np.float32),w[2*i+1].astype(np.float32)) for i in range(4)]
    def f(X,n=0):
        x=(X.astype(np.float32)-m)/s
        for i,(a,c) in enumerate(L):
            x=x@a.T+c
            if i<3: x=np.where(x>0,x,np.expm1(np.minimum(x,0)))
        return np.tanh(x)
    return f
names='s_33000 s_34000 s_35000 s_36000 s_37000 s_38000 s_39000 s_40000 s_41000 u_40000 u_41000 u_42000 u_43000 v_40000 v_41000 v_42000 v_43000 x_41000 x_42000 y_42000 z_40000 r_32000 m_28000 g_21000 g_20000 f_19000 b_15000 b_12000'.split()
f={}
for n in names:
    try: f[n]=make(n)
    except FileNotFoundError: print('missing',n)
Wm=WR[:3,:3]
def wr(U,t0,h):   # commanded wrist minus the reference, lab axes, mm
    g=np.minimum(np.maximum(np.arange(t0,t0+len(U))-9,0),704); return 20*np.array([Wm@R.from_quat(wref[a,h,3:]).apply(np.clip(u[40+3*h:43+3*h],-1,1)) for a,u in zip(g,U)])
S14='130614 130909 163538 163822 164134 164342 164458 164723 172811 173151 175227 175429 175638'.split(); X41=['160922','161133']; F4=['130614','130909','175227','175429']; OK='163822 164134 164342 164458 164723 172811 173151'.split()
V={}
for grp,rs in (('s39 runs',S14),('x41 runs',X41)):
    for r in rs:
        X=rec(r)['obs'][65:125]
        for n in f: U=own_filtered(f[n],X,0)[25:55]; V.setdefault((grp,n),[]).append(np.r_[wr(U,90,1).mean(0),wr(U,90,0).mean(0)])
print('commanded wrist minus reference at 1.8-2.4 s, mm: right x y z, left z | on the s39000 runs (sd over runs) | on the x41000 runs')
for n in f: a=np.array(V[('s39 runs',n)]); c=np.array(V[('x41 runs',n)]); print('%-8s R %5.1f %5.1f %5.1f (sd %.1f) L z %5.1f | R z %5.1f L z %5.1f'%(n,*a[:,:3].mean(0),a[:,2].std(),a[:,5].mean(),c[:,2].mean(),c[:,5].mean()))
Q={}
for lab,rs in (('39000 flew',F4),('joined flew',OK)):
    for r in rs:
        X=rec(r)['obs'][380:500]
        for n in f: U=own_filtered(f[n],X,0); Q.setdefault((lab,n),[]).append(np.c_[wr(U,380,0),wr(U,380,1),np.degrees(.25)*U[:,:40]][50:120])
print('\nsecond half, 8.6-10.0 s on identical observations: share = projection of (net - s39000) on (x41000 - s39000), 1 = like x41000; rest = what is left over against x41000, rms of 46 numbers (mm, deg)')
for n in f:
    out=[]
    for lab in ('39000 flew','joined flew'):
        a=np.array(Q[(lab,n)]).mean(1); s=np.array(Q[(lab,'s_39000')]).mean(1); x=np.array(Q[(lab,'x_41000')]).mean(1); d=(x-s); share=(((a-s)*d).sum(1)/(d*d).sum(1)); m=(a-s).mean(0); out.append('share %5.2f (%.2f) rest %4.1f Rwrist %5.1f %5.1f %5.1f Lx %5.1f Rring3 %5.1f'%(share.mean(),share.std(),np.sqrt(((a-x)**2).mean()),*m[3:6],m[0],m[6+34]))
    print('%-8s'%n,' | '.join(out))
print('names',J[34],J[33],J[35])
