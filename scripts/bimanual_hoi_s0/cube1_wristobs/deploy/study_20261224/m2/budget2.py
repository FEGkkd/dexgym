# time that any arm joint runs at the command speed limit (> 46 deg/s over 100 ms), per second of the task, 39000 against joined; and how far the wrists lag then
from lib import *
G={'39000':'130614 130909 175227 175429 175638'.split(),'joined':'163822 164134 164342 164458 164723 172811 173151'.split()}; Wd=[(0,2),(2,4),(4,5.8),(5.8,7),(7,8),(8,8.8),(8.8,9.5),(9.5,10.2),(10.2,11),(11,12),(12,14)]
def f(o):
    q=np.degrees(o['joints'][:,:14]); t=o['stamps'][:,1:3].astype(float); t=(t-t[0])*(1e-9 if t.max()>1e12 else 1); n=len(q); v=np.zeros((n,14))
    for h in (0,1):
        dt=t[5:,h]-t[:-5,h]; dt=np.where(dt<.06,np.nan,dt); v[5:,7*h:7*h+7]=np.nan_to_num((q[5:,7*h:7*h+7]-q[:-5,7*h:7*h+7])/dt[:,None])
    e=[np.degrees((R.from_quat(o['cmd'][:,7*h+3:7*h+7])*R.from_quat(o['wrist'][:,h,3:]).inv()).magnitude()) for h in (0,1)]; return np.abs(v)>46,np.array(e).T
for lab,rs in G.items():
    D=[f(rec(r)) for r in rs]
    for h,H in ((0,'L'),(1,'R')):
        print(lab.ljust(7),H,'share of time at the limit, % per run:',' | '.join('%.1f-%.1f:'%w+' '.join('%2.0f'%(100*x[int(50*w[0]):int(50*w[1]),7*h:7*h+7].any(1).mean()) for x,_ in D if len(x)>=50*w[1]) for w in Wd))
        print(' '*9,'wrist behind its command, deg mean:   ',' | '.join('%.1f-%.1f:'%w+' '.join('%2.0f'%e[int(50*w[0]):int(50*w[1]),h].mean() for x,e in D if len(x)>=50*w[1]) for w in Wd))
