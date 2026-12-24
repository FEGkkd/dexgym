# load of the left fingers at 7.7-7.9 s by group of simulated runs, against the robot
import numpy as np,glob
exec(open('/DATA/dexgym/wristobs/tmp/zs.py').read().split("sim=[]")[0]); J=[1,12,14,16,18]; f=lambda c,q: (c-q)[385:395].mean(0)
print('%-16s'%'robot',' '.join('%s %.1f/%.1f'%(N[j],*(f(rob[r]['cf'],rob[r]['q'])[j] for r in 'GH')) for j in J))
import sys
for g in sys.argv[1:]:
    v=[]; 
    for d in sorted(glob.glob(S+g+'/*')):
        try: h=np.degrees(np.load(d+'/hands.npz')['hands'])
        except Exception: continue
        if len(h)>400: v.append(f(h[:,:40],h[:,40:]))
    if v: v=np.array(v); print('%-16s'%g,' '.join('%s %.1f [%.0f]'%(N[j],np.median(v[:,j]),np.percentile(v[:,j],95)) for j in J),'runs',len(v))
