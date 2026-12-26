import sys,numpy as np
# lag of the measured wrist behind the commanded one, 1 ms steps, positions and rotation vectors, both sides
def lag(t,cmd,wr):
    out=[]
    for s in range(2):
        a,b=cmd[:,s,:3],wr[:,s,:3]; qa,qb=cmd[:,s,3:].copy(),wr[:,s,3:].copy()
        for q in (qa,qb):
            for i in range(1,len(q)):
                if (q[i]*q[i-1]).sum()<0: q[i]*=-1
        if (qa[0]*qb[0]).sum()<0: qb*=-1
        r=[]
        for x,y in ((a,b),(qa,qb)):
            best=[]
            for L in np.arange(0,.3,.002):
                m=t>t[0]+.3; xi=np.stack([np.interp(t[m]-L,t,x[:,k]) for k in range(x.shape[1])],1); e=y[m]-xi; best.append(((e-e.mean(0))**2).mean())
            r.append(int(1000*np.arange(0,.3,.002)[int(np.argmin(best))]))
        out.append(r)
    return out
if __name__=='__main__':
    from pathlib import Path
    d=Path.home()/'.local/state/dex-sim2real/pose_runs/20261223T200134'; n=146; L=lambda k:np.load(d/(k+'.npy'),mmap_mode='r')
    st=np.array(L('stamps'))[:n]; t=(st[:,0]-st[0,0])/1e9; tf=(st[:,1:3].mean(1)-st[0,0])/1e9; cmd=np.array(L('cmd'))[:n,:14].reshape(n,2,7); wr=np.array(L('wrist'))[:n]
    print('feedback age ms',np.percentile((st[:,0]-st[:,1])/1e6,[50,99]).round(1)); w=np.stack([[np.interp(t,tf,wr[:,s,k]) for k in range(7)] for s in range(2)]).transpose(2,0,1)
    print('real lag ms [position, rotation] L, R',lag(t,cmd,w)); np.savez('/tmp/claude-1000/s/019176107356/scratchpad/real_lag.npz',t=t,cmd=cmd,wr=w)
