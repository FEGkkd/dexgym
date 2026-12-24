# arm joints per run: fastest joints and where; the last 0.4 s before the arm stop of 175638 against the same time in the other runs
from lib import *
JN=[f'{h}{i+1}' for h in 'LR' for i in range(7)]
for r in '130614 130909 175227 175429 175638 163822 164134 164342 164458 164723 172811 173151'.split():
    o=rec(r); q=np.degrees(o['joints'][:,:14]); v=np.gradient(q,axis=0)*50; n=len(q); w=slice(446,467); a=np.abs(v)
    top=[(a[20:,j].max(),JN[j],(20+a[20:,j].argmax())/50) for j in range(14)]; top.sort(reverse=True)
    dt=np.diff(o['stamps'][:,0])*(1e3 if o['stamps'][:,0].max()<1e6 else 1e-6)
    print(r,n,'| fastest deg/s',' '.join('%s %.0f@%.1f'%(j,s,t) for s,j,t in top[:4]),'| 8.92-9.32 s right deg/s',' '.join('%4.0f'%a[w,j].max() for j in range(7,14)),'| right angles at 9.3 s',' '.join('%5.1f'%x for x in q[464,7:14]),'| control step ms max %.0f'%dt[20:].max())
