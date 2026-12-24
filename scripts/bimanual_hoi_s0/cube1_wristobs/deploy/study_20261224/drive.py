# finger drive identified from commands and angles at 50 Hz, the same way for the robot and for the simulated hands: delay, time constant, friction while moving and at rest (deg of command error), 0.2 s predictions, load of each window fitted
import numpy as np,glob,torch,sys,itertools
exec(open('/DATA/dexgym/wristobs/tmp/resp.py').read().split("def lag(")[0]); D={r:load(r) for r in 'GH'}; dev='cuda:1'
TAU=[.002,.005,.01,.015,.025,.04,.06,.09,.14]; DEL=[.0,.01,.02,.03,.04]; FR=[(.05,.05),(.3,.3),(.8,.8),(.2,.8),(.3,1.5),(.5,2.5),(.8,3.)]; H=10; dt=.002
def fit(sets):   # list of (c,q); returns error[tau,del,fr,joint] in deg, trimmed mean over windows
    C,Q=[],[]
    for c,q in sets:
        for s in range(8,len(c)-H-1,4): C.append(c[s-4:s+H+1]); Q.append(q[s:s+H+1])
    C=torch.tensor(np.array(C),device=dev,dtype=torch.float32); Q=torch.tensor(np.array(Q),device=dev,dtype=torch.float32); mv=(C.amax(1)-C.amin(1))>1.; out=np.zeros((len(TAU),len(DEL),len(FR),40))
    for i,d in enumerate(DEL):
        idx=[int(np.floor((s*dt-d)/.02+1e-9))+4-0 for s in range(int(H*.02/dt))]; e0=C[:,3+0]-Q[:,0] if d>0 else C[:,4]-Q[:,0]
        B=torch.stack([e0*a+b for a in (0,.5,1) for b in (-1.5,0,1.5)],0)
        for j,tau in enumerate(TAU):
            for k,(fk,fs) in enumerate(FR):
                q=Q[None,:,0].expand(9,-1,-1).clone(); v=(Q[:,0]*0)[None].expand(9,-1,-1).clone(); e=torch.zeros_like(q); g=1-np.exp(-dt/tau)
                for s in range(len(idx)):
                    u=C[:,idx[s]][None]-q-B; f=torch.where(v.abs()>0,fk,fs); m=u.abs()>f; v=torch.where(m,u-torch.sign(u)*fk,0*u); q=q+g*v
                    if (s+1)%10==0: e+=(q-Q[None,:,(s+1)//10]).abs()
                e=(e/H).amin(0); e=torch.where(mv,e,torch.nan); x=torch.nanquantile(e,torch.tensor([.1,.3,.5,.7],device=dev),0).mean(0); out[j,i,k]=x.cpu().numpy()
    return out
what={'robot':[D[r][:2] for r in 'GH'],'sim':[(D[r][0],D[r][2][i]) for r in 'GH' for i in (1,3)]}; E={}
for n,s in what.items():
    E[n]=fit(s); e=E[n]
    for h,sl in (('left',slice(0,20)),('right',slice(20,40))):
        x=e[...,sl].mean(-1); i=np.unravel_index(x.argmin(),x.shape); print(n,h,'all joints together: time constant %.0f ms, delay %.0f ms, friction moving/rest %s deg, error %.2f deg'%(1e3*TAU[i[0]],1e3*DEL[i[1]],FR[i[2]],x.min()),'| error by time constant',{int(1e3*t):round(float(x[a].min()),2) for a,t in enumerate(TAU)},'| by friction',{str(f):round(float(x[:,:,a].min()),2) for a,f in enumerate(FR)})
print('joint: robot tau ms, friction | sim tau, friction')
for j in range(40):
    o=[]
    for n in E: x=E[n][...,j]; i=np.unravel_index(x.argmin(),x.shape); o.append('%3.0f ms +%2.0f %s (%.2f)'%(1e3*TAU[i[0]],1e3*DEL[i[1]],FR[i[2]],x.min()))
    print('%-10s'%N[j],' | '.join(o))
