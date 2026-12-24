# whysum.py GROUP...: per variant success, where it was lost, block behind (long axis) in the first turn, sink at 8.2 s, error by phase
from lib import *; import glob
from collections import defaultdict
S=W+'code/artifacts/cube_new1/sim2sim/'; W3=WR[:3,:3]
def left_z(c,i):
    g=max(i-9,0); A_=R.from_quat(c[3:7]).as_matrix()[:,2]; s=np.sign((wref[g,0,:3]-wref[g,1,:3])@A_); e=c[:3]+s*.05*A_; o=oref[g]; B_=R.from_quat(o[3:7]).as_matrix()[:,2]; s=np.sign((wref[g,0,:3]-wref[g,1,:3])@B_); return 1e3*(W3@(e-(o[:3]+s*.05*B_)))[2]
def runs(g):
    for d in sorted(glob.glob(S+g+'/*/hands.npz')):
        n=d.split('/')[-2]; h=np.load(d); yield (n.split('__')[0] if '__' in n else g),n.split('__')[-1],h
def one(h):
    e=h['err']; c=h['cube']; n=len(e); ok=n>=714 and np.median(e[-5:,1])<=30 and e[-5:,0].max()<60
    at=lambda t: e[int(t*50),1] if n>t*50 else np.nan
    z=min(left_z(c[i],i) for i in range(410,426,2)) if n>426 else np.nan
    return dict(ok=ok,n=n,e36=at(3.6),e4=at(4),e55=at(5.5),e6=at(6),e8=at(8),e10=at(10),z=z)
def table(groups):
    G=defaultdict(list)
    for a in groups:
        for g in a.split('+'):
            for v,c,h in runs(g): G[(v if v!=g else a, )+((g.split('_x')[-1].split('_')[0],) if g.startswith('wy') else ('',))].append(dict(one(h),c=c))
    return G
if __name__=='__main__':
    print('%-34s %5s %8s | lost before 4.5 / 5.8 / 8.6 / 12 / end | first turn >30 deg off at 4 s | sink>12 >18 of | median err 4 5.5 6 8 10 s'%('variant','x','success'))
    for k,v in sorted(table(sys.argv[1:]).items()):
        n=np.array([x['n'] for x in v]); z=np.array([x['z'] for x in v]); m=lambda q: np.nanmedian([x[q] for x in v]); L=[(n<225).sum(),((n>=225)&(n<290)).sum(),((n>=290)&(n<430)).sum(),((n>=430)&(n<600)).sum(),((n>=600)&(n<714)).sum()]
        print('%-34s %5s %3d /%3d | %2d %2d %2d %2d %2d | %2d | %2d %2d of %2d | %3.0f %3.0f %3.0f %3.0f %3.0f'%(k[0],k[1],sum(x['ok'] for x in v),len(v),*L,sum(not x['e4']<30 for x in v),(z<-12).sum(),(z<-18).sum(),(~np.isnan(z)).sum(),m('e4'),m('e55'),m('e6'),m('e8'),m('e10')))
