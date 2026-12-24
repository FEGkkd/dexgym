# right and left wrist: command minus real pose, 8.6-9.34 s, all runs; what was different in 175638 before the arm stop
from lib import *; import lib
o0=None
for r in '130614 130909 175227 175429 175638 163822 164134 164342 164458 164723 172811 173151'.split():
    o=rec(r); n=len(o['cmd']); out=[]
    for h in (1,0):
        c=o['cmd'][:,7*h:7*h+7]; w=o['wrist'][:,h]; d=1e3*np.linalg.norm(c[:,:3]-w[:,:3],axis=1); a=np.degrees((R.from_quat(c[:,3:7])*R.from_quat(w[:,3:]).inv()).magnitude())
        out.append(' '.join('%3.0f/%-2.0f'%(d[t],a[t]) for t in range(436,min(n,468),3))+' | max whole run %.0f mm %.1f deg at %.1f s'%(d[20:].max(),a[20:].max(),(20+a[20:].argmax())/50))
    s=o['stamps']; print(r,n,'R',out[0]); print(' '*10,'L',out[1])
