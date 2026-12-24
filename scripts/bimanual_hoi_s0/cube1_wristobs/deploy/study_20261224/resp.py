# finger response with identical commands: robot runs G/H against the simulated hands of seen1. lag, creep and sticking by joint
import numpy as np,glob,sys
F5=('thumb','index','middle','ring','little'); N=[f'{h} {f}{k}' for h in 'LR' for f in F5 for k in range(4)]
R={'G':'20261224T130614','H':'20261224T130909'}
def load(r):
    ro=np.load(f'/DATA/dexgym/wristobs/tmp/rob/{R[r]}_obs.npy')[:625]; q=np.degrees(np.c_[ro[:,416:436],ro[:,416+595:436+595]]).astype(float); c=np.degrees(np.load(f'/DATA/dexgym/wristobs/tmp/rep2/{r}.npy')[:,14:54])[:625].astype(float)
    S=[]
    for d in sorted(glob.glob(f'/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/seen1/s_*_{r}')):
        h=np.load(d+'/hands.npz')['hands']
        if len(h)>=625: S.append(np.degrees(h[:625,40:]).astype(float))
    return c[:len(q)],q,np.array(S)
def lag(c,q):  # controls by which the angle's change follows the command's change, best correlation, sub-sample
    dc,dq=np.diff(c,axis=0),np.diff(q,axis=0); L=range(0,12); out=[]
    for j in range(40):
        x=[np.corrcoef(dc[:len(dc)-l,j],dq[l:,j])[0,1] for l in L]; k=int(np.nanargmax(x)); out.append((k+(0 if k in (0,11) else .5*(x[k-1]-x[k+1])/(x[k-1]-2*x[k]+x[k+1])),x[k]))
    return np.array(out)
D={r:load(r) for r in 'GH'}; print('sims',{r:D[r][2].shape for r in D})
Lr=np.mean([lag(D[r][0],D[r][1]) for r in 'GH'],0); Ls=np.mean([lag(D[r][0],s) for r in 'GH' for s in D[r][2]],0); sp=np.std([lag(D['G'][0],s)[:,0] for s in D['G'][2]],0)
# creep: with the command still for 5 controls, how fast does the angle still move; error left when it stands
def still(c,q):
    m=np.zeros(c.shape,bool)
    for t in range(6,len(c)): m[t]=np.abs(c[t-5:t+1]-c[t]).max(0)<.05
    v=np.abs(np.gradient(q,axis=0))*50; return m,v
E=lambda f: np.array([np.sqrt(np.mean([(f(r)[:,j]**2).mean() for r in 'GH'])) for j in range(40)])
er=E(lambda r: D[r][1]-D[r][0]); es=np.array([np.sqrt(np.mean([((s-D[r][0])[:,j]**2).mean() for r in 'GH' for s in D[r][2]])) for j in range(40)])
# frozen: share of time the joint moves less than 1.5 deg/s while the command moves more than 10 deg/s (over 3 controls); snaps: moves over 100 deg/s with the command under 40
def frz(c,q):
    dc=np.abs(c[3:]-c[:-3])/.06; dq=np.abs(q[3:]-q[:-3])/.06; v1=np.abs(np.diff(q,axis=0))*50; vc=np.abs(c[3:]-c[:-3])[:]/.06; return ((dq<1.5)&(dc>10)).sum(0)/np.maximum((dc>10).sum(0),1),((v1[2:]>100)&(vc[:len(v1)-2]<60)).sum(0)
fr=np.mean([frz(*D[r][:2]) for r in 'GH'],0); fs=np.mean([frz(D[r][0],s) for r in 'GH' for s in D[r][2]],0)
print('joint: lag ms robot / sim(+-) | rms error deg robot / sim | frozen while commanded % robot / sim | snaps per run robot / sim')
for j in range(40): print('%-10s %4.0f / %4.0f (%2.0f) | %4.1f / %4.1f | %3.0f / %3.0f | %4.1f / %4.1f'%(N[j],20*Lr[j,0],20*Ls[j,0],20*sp[j],er[j],es[j],100*fr[0,j],100*fs[0,j],fr[1,j],fs[1,j]))
print('median lag robot %.0f sim %.0f; frozen %.0f / %.0f %%; snaps per run all joints %.0f / %.0f'%(20*np.median(Lr[:,0]),20*np.median(Ls[:,0]),100*fr[0].mean(),100*fs[0].mean(),fr[1].sum(),fs[1].sum()))
