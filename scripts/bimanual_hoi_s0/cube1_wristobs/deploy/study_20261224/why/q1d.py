# how late the right wrist's sideways sweep of the first turn is (world y of the wrist itself, not relative to the reference): time at which half of the way between 2.4 and 3.3 s is done; reference, 39000, x41000
from lib import *
Wm=WR[:3,:3]; i=np.arange(120,170)
def half(y): y=np.interp(np.arange(120,169.01,.05),i,y); a,b=y[0],y[-1]; k=np.argmax(np.abs(y-a)>=abs(b-a)/2); return (120+.05*k)/50
g=i-9; Yr=1e3*wref[g,1,:3]@Wm.T; k=int(np.argmax(np.ptp(Yr,axis=0))); print('largest motion of the reference in world axis','xyz'[k],'by mm',np.ptp(Yr,axis=0).round(0),'half way at %.3f s'%half(Yr[:,k]))
for lab,rs in (('39000',NOON+SUC),('x41000',X41)):
    for ax in range(3):
        if np.ptp(Yr[:,ax])<15: continue
        W_=[half((1e3*rec(r)['wrist'][i,1,:3]@Wm.T)[:,ax]) for r in rs]; C_=[half((1e3*rec(r)['cmd'][i,7:10]@Wm.T)[:,ax]) for r in rs]; print(lab,'xyz'[ax],'reference %.3f'%half(Yr[:,ax]),'wrist',np.round(W_,3),'command',np.round(C_,3))
