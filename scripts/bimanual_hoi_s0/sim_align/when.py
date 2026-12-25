"""when.py TAG...: at what time do exam runs that lose the block first go more than 30 deg off?  Compare with the robot: 39000 from 9.5 s, k8@22000 10.2 and 11.0 s, 41000 2.5 to 4 s."""
import sys
from compare import *
def f(a):
    r=load(a)
    if r is None: return None
    e=np.linalg.norm(r['e'][:N,3:],axis=1); p=np.linalg.norm(r['e'][:N,:3],axis=1); k=np.flatnonzero((e>30)&(t[:len(e)]>=2)); return r['kept'], (k[0]/50 if len(k) else np.nan), r['n']/50
if __name__=='__main__':
    with Pool(8) as P:
        for q in ("k6_20000", "k8_22000", "v_42000", "s_39000", "x_41000"):
            for g in sys.argv[1:]:
                Y=[y for y in P.map(f,sorted(glob.glob(str(DATA/f'out/{g}/*_{q}__*/truth.npy')))) if y]; print(q,g,'first over 30 deg at s, lost runs:',' '.join('%.1f'%y[1] for y in sorted(Y,key=lambda y:y[1]) if not y[0]))
