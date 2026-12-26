# per run of the new exam: outcome, when it ends, when the block leaves the reference for good (>20 deg), left end height at 8.2-8.5 s, and the drawn gaps; then success against each drawn value
import numpy as np,glob,sys,json,os
S='/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/'
src=open('/DATA/dexgym/wristobs/tmp/mode.py').read().split("X,Y,L")[0]; sys.argv=[sys.argv[0]]+sys.argv[1:]; exec(src); TAGS=sys.argv[1:]
D=[]
for g in TAGS:
    j=None
    for d in sorted(glob.glob(S+g+'/r1_*')):
        try: h=np.load(d+'/hands.npz')
        except Exception: continue
        e=h['err']; c=h['cube']; n=len(e); good=n>=714 and np.median(e[-5:,1])<=30 and e[-5:,0].max()<60
        above=np.where(e[:,1]>20)[0]; k=n
        while k>0 and e[k-1,1]>20: k-=1
        D.append(dict(g=g,n=n,good=good,leave=k/50 if not good else np.nan,end=n/50,sink=min(left_z(c[i],i) for i in (410,414,418,422,424)) if n>426 else np.nan,mm=e[-1,0],deg=e[-1,1],d=d,j=j))
print(len(D),'runs, failed',sum(not x['good'] for x in D))
print('failed: end s  | leaves ref (>20 deg) s | left end mm at 8.2-8.5 | last mm, deg')
for x in D:
    if not x['good']: print('  %-24s %-14s %5.1f %5.1f %5.0f %5.0f %4.0f'%(x['g'][2:],x['d'].split('/')[-1],x['end'],x['leave'],x['sink'],x['mm'],x['deg']))

