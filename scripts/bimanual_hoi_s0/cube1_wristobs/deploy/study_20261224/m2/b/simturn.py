# block turn about its long axis (since 3.72 s ref) in simulated runs
import sys; sys.path.insert(0,'/DATA/dexgym/wristobs/tmp/m2'); from lib import *; import glob
S=W+'code/artifacts/cube_new1/sim2sim/'
g=np.minimum(np.maximum(np.arange(760)-9,0),704)
def tw(q): d=(R.from_quat(q[:-1]).inv()*R.from_quat(q[1:])).as_rotvec(degrees=True); return np.r_[np.zeros((1,3)),np.cumsum(d,0)]
RT=tw(oref[g,3:7])[:,2]
def zerr(c,lat=2):   # signed error about own long axis, block pose c at each control, shown as the localizer would (lat controls late)
    n=len(c); r=(R.from_quat(oref[g[:n],3:7]).inv()*R.from_quat(np.r_[np.repeat(c[:1,3:7],lat,0),c[:n-lat,3:7]])).as_rotvec(degrees=True); return r[:,2]
def loadg(gs):
    out=[]
    for a in gs:
        for d in sorted(glob.glob(S+a+'/*/hands.npz')): h=np.load(d); out.append((a,d.split('/')[-2],h))
    return out
if __name__=='__main__':
    L=loadg(sys.argv[1:]); print(L[0][2].files,{k:L[0][2][k].shape for k in L[0][2].files})
    T=[200,210,216,220,225,235,245,255,265,275,285,295,310,330]
    print(' '*40,' '.join('%5.2f'%(t/50) for t in T)); 
    for a,n,h in L:
        z=zerr(h['cube']); print((a[:22]+' '+n[-24:]).ljust(40),' '.join('%5.0f'%z[t] if len(z)>t else '    -' for t in T),len(z))
