# question 1: the same recorded robot observations given to several networks; commands in the first turn
from lib import *
T0,T1=[int(float(x)*50) for x in (sys.argv[1:3] if len(sys.argv)>2 else (2.0,3.5))]; names='s_39000 z_40000 v_41000 x_41000 g_21000 r_32000 m_28000'.split(); f={n:net(n) for n in names}
SC=np.r_[np.full(40,np.degrees(.25)),np.full(6,25.),np.full(6,15.)]   # deg, mm, deg
# layout of the action history in the observation
F_=len(P0.ahead); per=F_*(9+20+9)+36+20+20+6+3; blk=per+130; H=[per,blk+per]
def hist(obs,own):   # own (T,52): filtered actions of the asked network; newest first, 5 of them
    o=obs.copy()
    for t in range(len(o)):
        for h in range(2):
            for k in range(5):
                u=own[t-1-k] if t-1-k>=0 else None
                if u is not None: s=H[h]+26*k; o[t,s:s+20]=u[20*h:20*h+20]; o[t,s+20:s+23]=u[40+3*h:43+3*h]; o[t,s+23:s+26]=u[46+3*h:49+3*h]
    return o
def own_filtered(fn,obs,start):   # let the network filter and remember its own actions while the state is the robot's
    X=obs.copy(); U=np.zeros((len(obs),52)); al=np.r_[np.full(40,.3),np.full(12,.2)]
    A0=np.zeros((5,52))
    for h in range(2):
        for k in range(5): s=H[h]+26*k; A0[k,20*h:20*h+20]=X[0,s:s+20]; A0[k,40+3*h:43+3*h]=X[0,s+20:s+23]; A0[k,46+3*h:49+3*h]=X[0,s+23:s+26]
    for t in range(len(X)):
        for h in range(2):
            for k in range(5): s=H[h]+26*k; X[t,s:s+20]=A0[k,20*h:20*h+20]; X[t,s+20:s+23]=A0[k,40+3*h:43+3*h]; X[t,s+23:s+26]=A0[k,46+3*h:49+3*h]
        u=al*fn(X[t:t+1])[0]+(1-al)*A0[0]; A0=np.r_[u[None],A0[:-1]]; U[t]=u
    return U
if __name__=='__main__':
    sets={'39000 obs (5 successes)':SUC,'39000 obs (noon)':NOON,'x41000 obs':X41}; lab=J+['Lx','Ly','Lz','Rx','Ry','Rz','Lrx','Lry','Lrz','Rrx','Rry','Rrz']; O={}
    for sn,rs in sets.items():
        U={n:[] for n in names}
        for r in rs:
            o=rec(r); X=o['obs'][T0-25:T1]
            assert np.allclose(hist(X,np.zeros((len(X),52)))[0],X[0])
            for n in names: U[n].append(own_filtered(f[n],X,0)[25:]*SC)
        U={n:np.array(v) for n,v in U.items()}; O[sn]=U; print('\n==',sn,'filtered command minus the one of s_39000, mean over',sys.argv[1:3],'s; sd between runs of s_39000')
        base=U['s_39000'].mean(1); d={n:U[n].mean(1)-base for n in names}; sc=np.abs(d['x_41000'].mean(0)); order=np.argsort(-sc)[:16]
        print('%-12s'%'joint',' '.join('%9s'%n for n in names)); 
        for j in order: print('%-12s'%lab[j],'%9.1f'%base[:,j].mean(),' '.join('%9.1f'%d[n][:,j].mean() for n in names[1:]),'  | spread %.1f'%base[:,j].std())
        print('rms fingers  ',' '.join('%s %.1f'%(n,np.sqrt((d[n][:,:40]**2).mean())) for n in names[1:]),'| wrists mm',' '.join('%s %.1f'%(n,np.sqrt((d[n][:,40:46]**2).mean())) for n in names[1:]))
    np.savez(f'/DATA/dexgym/wristobs/tmp/why/q1_{T0}_{T1}.npz',**{f'{a}|{n}':v for a,U in O.items() for n,v in U.items()})
