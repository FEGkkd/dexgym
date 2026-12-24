# robot states of the recorded runs as start states: q (corrected reading), wrists (believed + offset fitted from the contacts), block, speeds from smoothed differences
import sys; sys.path.insert(0,'/DATA/dexgym/wristobs/tmp/m2'); from lib import *; from q4 import blk; import json
from scipy.signal import savgol_filter as sg
F_=len(P0.ahead); per=F_*38+36; full=per+20+20+6+3+130; ADD=np.array([[.6,4.2,-.2],[-1.6,-.3,-1.5]])*np.array([-1,-1,1.])/1000
RUNS_='163822 164134 164342 164458 164723 172811 173151 130614 130909 175227 175429'.split(); T=[int(round(x*50)) for x in np.arange(5.8,10.81,.2)]
B={k:[] for k in 'frame q qd wrist wrist_twist obj obj_twist run time'.split()}
def tw(p):  # smoothed pose -> twist
    v=sg(p[:,:3],7,2,deriv=1,delta=.02,axis=0); r=R.from_quat(p[:,3:]); w=np.zeros((len(p),3)); w[2:-2]=(r[4:]*r[:-4].inv()).as_rotvec()/.08; return np.c_[v,w]
for ri,r in enumerate(RUNS_):
    o=rec(r); X=o['obs']; q=np.c_[X[:,per:per+20],X[:,full+per:full+per+20]]; read=o['joints'][:,14:]; 
    if ri in (0,7): print(r,'corrected minus raw reading, deg (first 12)',np.degrees(q-read).mean(0)[:12].round(1))
    qd=sg(q,7,2,deriv=1,delta=.02,axis=0); c,ok=blk(o); w=o['wrist'][:,:,:7]
    wt=np.stack([tw(w[:,h]) for h in (0,1)],1); ot=tw(np.c_[sg(c[:,:3],5,2,axis=0),c[:,3:]])
    for t in T:
        if t+3>=len(q) or not ok[t]: continue
        B['frame'].append(t-9); B['q'].append(q[t]); B['qd'].append(qd[t]); W_=w[t].copy(); W_[:,:3]+=ADD; B['wrist'].append(W_); B['wrist_twist'].append(wt[t]); B['obj'].append(c[t]); B['obj_twist'].append(ot[t]); B['run'].append(ri); B['time'].append(t/50)
B={k:np.array(v) for k,v in B.items()}; np.savez(W+'tmp/m2/c/robot_states.npz',names=RUNS_,**B); print({k:v.shape for k,v in B.items()}); g=B['frame']
print('wrist from reference mm: median %.1f max %.1f'%((lambda d:(np.median(d),d.max()))(1e3*np.linalg.norm(B['wrist'][...,:3]-wref[g,:,:3],axis=-1))),'speeds 99%%: finger %.1f rad/s wrist %.2f m/s block %.2f m/s %.1f rad/s'%tuple(np.percentile(np.abs(x),99) for x in (B['qd'],B['wrist_twist'][...,:3],B['obj_twist'][:,:3],B['obj_twist'][:,3:])))
