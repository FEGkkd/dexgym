"""finger_delay.py: how long after its command does a finger in the air move, robot against exam (reads tracks/)."""
# delay of the fingers behind their commands in free air: pure delay T minimising |q(t) - cmd(t-T) - const| ; robot against exam
import sys,glob; from common import *
T=DATA/'tracks'; Ts=np.arange(0,.13,.005); np.set_printoptions(precision=0,suppress=True,linewidth=200)
def cost(z,far=5.,offset=0.):
    q=np.degrees(z['q']).astype(float); c=np.degrees(z['cmd']).astype(float); n=len(q); t=np.arange(n)*.02; E=np.full((40,len(Ts)),np.nan); B=np.zeros(40)
    for i in range(10):
        g=np.where(np.isfinite(z['L'][:,i,0]),z['L'][:,i,0],30); free=np.array([g[max(k-3,0):k+2].min()>far for k in range(n)]); free[:15]=False
        if free.sum()<60: continue
        for j in range(4*i,4*i+4):
            # hold: command k acts from t_k on (zero order), so average the held command
            v=np.gradient(q[:,j])[free]
            if v.std()*50<15: continue
            for a,tt in enumerate(Ts):
                x=t[free]-tt; k=np.clip(np.ceil(x/.02-1e-9).astype(int)-1,0,n-1); 
                cc=np.interp(x-.01,t,c[:,j])   # linear between controls, centred on the hold
                r=q[free,j]-cc; d=np.diff(np.where(np.r_[np.diff(np.flatnonzero(free))==1,False],1,0)); E[j,a]=((r-r.mean())**2).sum()
    return E
for p in ('fc_46000','v_42000','k6_20000','k8_22000'):
    o=[]
    for G in ([T/f'{x}.npz' for x in RUNS[p]],sorted(glob.glob(str(T/f'{p}_main__*')))[:8]):
        E=np.nansum([np.nan_to_num(cost(np.load(f))) for f in G],0); ok=E.sum(1)>0; b=np.where(ok,1000*Ts[E.argmin(1)],np.nan); tot=[1000*Ts[E[[j for j in range(40) if ok[j] and j%4==m]].sum(0).argmin()] for m in range(4)]; o.append((b,tot))
    print(p,'best pure delay ms by joint 1-4: robot',o[0][1],'exam',o[1][1],'| median over joints robot %.0f exam %.0f'%(np.nanmedian(o[0][0]),np.nanmedian(o[1][0])))
