"""short replays of robot runs no fit has seen (24 December and later), with and without the drag, and with less friction"""
import sys, os
from fit import *
R0=sys.argv[2].split(','); X=np.r_[np.load(sys.argv[1])['mean'],np.zeros(9)][:79]; V=((0,1),(.15,1),(.3,1),(.6,1),(0,1.35),(0,.6),(.3,.6))
def g(a):
    (s,u),r=a; r=flown(r); c=case(np.r_[X[:78],s]); c['mu']=np.asarray(c['mu'])*u
    try: o=replay(r,c,ahead=10,at=(10,),last=min(N,r['n'])-25)
    except Exception as e: return None
    d=np.linalg.norm(o['drift'][:,0,3:],axis=1); return o['k'],d
if __name__=='__main__':
    with Pool(int(os.environ.get('JOBS',14))) as p: Y=p.map(g,[(v,r) for r in R0 for v in V],chunksize=1)
    print('turn error deg 0.2 s after release, median and rms (single releases capped at 25); drag N, friction factor:','  '.join('%g/%g'%v for v in V)); Y=[Y[i:i+len(V)] for i in range(0,len(Y),len(V))]; T=[]
    for r,y in zip(R0,Y):
        if any(x is None for x in y): print(r,'failed'); continue
        f=[(np.nanmedian(d),np.sqrt(np.mean(np.minimum(np.nan_to_num(d,nan=25),25)**2))) for k,d in y]; T.append(f); print(r,len(y[0][0]),'  '.join('%4.1f %4.1f'%x for x in f))
    print('mean                 ','  '.join('%4.1f %4.1f'%tuple(x) for x in np.mean(T,0)))
