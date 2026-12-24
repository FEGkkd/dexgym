# ana.py TAG... : per group the block error about its own axes and the wrists at some times, robots still flying (median, and share beyond limits)
import numpy as np,sys
for tag in sys.argv[1:]:
    z=np.load(f'/DATA/dexgym/wristobs/tmp/m2/c/{tag}.npz'); m=int(z['m']); R=z['rec']; T=np.arange(R.shape[1])*5/50   # control k -> k/50 s
    print(tag,'columns: block rot x y z deg | R wrist z mm at 2.1 s | block rot at 10.0: x y z | at 10.5: x y z | L wrist x, R wrist x at 9.8 | rot norm 90% at 9, 10, 11 s | share > 30 deg ever after 8.6')
    for i,n in enumerate(z['names']):
        r=R[i*m:i*m+m]; al=r[...,-1]>0; a=lambda t:int(round(t*10)) if int(round(t*10))<r.shape[1] else None
        def md(t,c):
            k=a(t)
            return np.full(len(c),np.nan) if k is None else np.median(r[al[:,k],k][:,c],0)
        rot=np.linalg.norm(r[...,:3],axis=-1); rot=np.where(al,rot,np.nan); q=lambda t: np.nanpercentile(rot[:,a(t)],90) if a(t) else np.nan
        late=np.nanmax(rot[:,86:],1) if r.shape[1]>90 else np.full(m,np.nan)
        print('%-34s succ %3d | at 3 s |%4.0f| 5 s |%4.0f| Rz %5.1f | %5.1f %5.1f %5.1f | %5.1f %5.1f %5.1f | %5.1f %5.1f | %3.0f %3.0f %3.0f | %.2f'%(n,z['good'][i*m:i*m+m].sum(),np.linalg.norm(md(3,[0,1,2])),np.linalg.norm(md(5,[0,1,2])),md(2.1,[11])[0],*md(10,[0,1,2]),*md(10.5,[0,1,2]),md(9.8,[6])[0],md(9.8,[9])[0],q(9),q(10),q(11),np.nanmean(late>30)))
