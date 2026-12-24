# finger angles / commands / loads robot against the simulated exam at some times: largest standing gaps
from b1 import *; import glob
S=W+'code/artifacts/cube_new1/sim2sim/'; H=[]
for a in ('e_new1_s_39000_x0.7_32','e_new1_s_39000_x1_32'):
    for d in sorted(glob.glob(S+a+'/*/hands.npz')):
        h=np.load(d)['hands']; 
        if len(h)>300: H.append(h[:300])
H=np.degrees(np.array(H)); RBc=np.degrees(np.array([O[r]['cmd'][:300,14:] for r in LAG+NO])); RBq=np.degrees(np.array([O[r]['joints'][:300,14:] for r in LAG+NO])); lab=np.arange(12)<7
for t in (50,125,150,185,200,215,250):
    w=slice(t-2,t+3); a=RBq[:,w].mean(1); s=H[:,w,40:].mean(1); c=RBc[:,w].mean(1); sc=H[:,w,:40].mean(1); g=a.mean(0)-s.mean(0); z=g/np.sqrt(a.std(0)**2+s.std(0)**2+.3**2); o=np.argsort(-np.abs(g))[:9]
    print('%.2f s angle robot-sim:'%(t/50),'; '.join('%s %.1f (sd %.1f/%.1f; cmd %.1f)'%(J[j],g[j],a[:,j].std(),s[:,j].std(),c[:,j].mean()-sc[:,j].mean()) for j in o))
for j in (13,17,12,16,0,2,28,29):
    print(J[j],'angle robot|sim, load robot|sim',' '.join('%.2f: %.1f|%.1f, %.1f|%.1f;'%(t/50,RBq[:,t,j].mean(),H[:,t,40+j].mean(),(RBc-RBq)[:,t,j].mean(),(H[:,t,j]-H[:,t,40+j]).mean()) for t in (50,125,140,150,170,185,200,215)))
