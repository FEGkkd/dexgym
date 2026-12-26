# robot against the runs flying themselves: the wrist part of the action (what the policy wants) from 7.0 s on, and which input groups and which single columns make the difference
exec(open('/DATA/dexgym/wristobs/tmp/sysdiff.py').read().split("T=[(350")[0]); import sys
F5=('thumb','index','middle','ring','little'); L=[np.load(d+'/obs.npy') for d in sorted(glob.glob('/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/cl_obs/*')) if __import__('os').path.exists(d+'/obs.npy')]; L=[x for x in L if len(x)>=430]
S=np.stack([x[:430,:1199] for x in L]).astype(f4); B=np.stack([act(x) for x in S]); K=['Lx','Ly','Lz','Lrx','Lry','Lrz','Rx','Ry','Rz','Rrx','Rry','Rrz']; print(len(L),'runs')
RO=[np.load(f'/DATA/dexgym/wristobs/tmp/rob/{r}_obs.npy')[:430].astype(f4) for r in ('20261224T130614','20261224T130909')]; A=[act(x) for x in RO]
for x in range(340,425,10):
    y=x+10; m_=B[:,x:y,40:].mean(1); lo,hi=np.percentile(m_,[5,95],0); md=np.median(m_,0); v=[a[x:y,40:].mean(0) for a in A]; o=['%s %.2f/%.2f sim %.2f [%.2f,%.2f]'%(K[j],v[0][j],v[1][j],md[j],lo[j],hi[j]) for j in range(12) if min(v[0][j],v[1][j])>hi[j]+.03 or max(v[0][j],v[1][j])<lo[j]-.03]
    e=np.mean(v,0)-B[:,x:y,40:].mean((0,1)); sh=[]
    for g,sl in G.items():
        z=[]
        for ro in RO:
            for s_ in S[::4]: q=ro[x:y].copy(); q[:,sl]=s_[x:y,sl]; z.append((act(ro[x:y])-act(q)).mean(0)[40:])
        sh.append((float(np.mean(z,0)@e/(e@e)),g))
    print('%.1f-%.1f s wants'%(x/50,y/50),'; '.join(o) or '-'); print('      by input:','; '.join('%s %.0f %%'%(g,100*c) for c,g in sorted(sh,key=lambda t:-abs(t[0]))[:6]))
