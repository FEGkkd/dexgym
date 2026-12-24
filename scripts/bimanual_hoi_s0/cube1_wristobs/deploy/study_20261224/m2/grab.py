import pickle,glob,os,bisect
D=os.path.expanduser('~/dexgym/artifacts/robot_video_20261224/rec/'); O='/tmp/claude-1000/s/019176107356/scratchpad/new/fr/'
T={'201827':1798114707580085195,'201943':1798114783123279070,'202123':1798114883224636416,'202256':1798114976647856016,'202530':1798115130622898564,'202642':1798115202915426155,'202755':1798115275483547372}
want=[(r,t0,x) for r,t0 in T.items() for x in ((0.,3.3,14.2) if r!='202642' else (0.,3.3,3.6,3.8,4.0,4.1,4.5,5.0,5.5,6.0,6.5))]
F=sorted(glob.glob(D+'*.pkl')); S=[int(os.path.basename(f)[:-4]) for f in F]; need={}
for r,t0,x in want: k=bisect.bisect(S,int(t0+x*1e9)); [need.setdefault(j,[]).append((r,t0,x)) for j in (k-1,k) if 0<=j<len(F)]
best={}
for j,W in sorted(need.items()):
    a=pickle.load(open(F[j],'rb'))
    for r,t0,x in W:
        p=min(a,key=lambda p:abs(p['t']-t0-x*1e9)); d=abs(p['t']-t0-x*1e9)
        if (r,x) not in best or d<best[r,x][0]: best[r,x]=(d,p['jpg'].tobytes())
    del a
for (r,x),(d,b) in best.items():
    if d<.1e9: open(O+f'{r}_{x:05.2f}.jpg','wb').write(b)
    else: print('no picture',r,x,d/1e9)
