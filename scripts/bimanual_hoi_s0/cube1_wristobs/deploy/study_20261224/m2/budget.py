# joint speed averaged over 100 ms (what the arm lags behind by): how close each run comes to the command limit of 48.6 deg/s, and what a limit of 45.4 (28 %) would cost
from lib import *
JN=[f'{h}{i+1}' for h in 'LR' for i in range(7)]; tot=[0,0]
for r in '130614 130909 160922 161133 163822 164134 164342 164458 164723 172811 173151 175227 175429 175638'.split():
    o=rec(r); q=np.degrees(o['joints'][:,:14]); t=o['stamps'][:,1:3].astype(float); n=len(q); t=(t-t[0])*(1e-9 if t.max()>1e12 else 1)
    v=np.zeros((n-5,14))
    for h in (0,1):
        dt=t[5:,h]-t[:-5,h]; dt=np.where(dt<.06,np.nan,dt); v[:,7*h:7*h+7]=(q[5:,7*h:7*h+7]-q[:-5,7*h:7*h+7])/dt[:,None]
    a=np.abs(v[20:]); a=np.nan_to_num(a); hi=a.max(1); j=a.argmax(1); i=hi.argmax()
    ex=np.clip(a-45.4,0,None); extra=0
    for c in range(14):       # angle that would be left behind when the limit is 45.4, largest within one stretch
        s=0
        for x in ex[:,c]: s=s+x*.02 if x>0 else 0; extra=max(extra,s)
    near=(hi>46); runs=int((np.diff(np.r_[0,near.astype(int)])==1).sum()); tot[0]+=runs; tot[1]+=1
    print(r,n,'max of 100 ms mean %.1f deg/s (%s at %.1f s)'%(hi[i],JN[j[i]],(i+20)/50),'| above 46: %d stretches, %.2f s, joints %s'%(runs,near.sum()/50,' '.join(sorted({JN[k] for k in j[near]}))),'| left behind at 45.4: %.1f deg'%extra,'| near 9.0-9.34 s %.1f'%hi[430:447].max())
print('stretches at the limit',tot[0],'in',tot[1],'runs; lag at 48.6 deg/s and 100 ms = %.2f deg, limit 5.00'%(48.6*.1))
