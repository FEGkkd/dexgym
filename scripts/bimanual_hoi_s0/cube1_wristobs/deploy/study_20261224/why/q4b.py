# delays of fingers and arms per robot run (shift that fits the command best, 0.5-3 s and 3-8 s), gaps of the localizer, block start
from lib import *
def lag(a,b,s,e):   # b follows a by k controls (parabola through the best three)
    best=[]
    for k in range(0,14):
        d=(b[s+k:e]-a[s:e-k]); d=d-d.mean(0); best.append((d**2).mean())
    k=int(np.argmin(best)); 
    if 0<k<13: y0,y1,y2=best[k-1:k+2]; k=k+.5*(y0-y2)/(y0-2*y1+y2)
    return 20*k
print('run    policy            fingers ms | left wrist ms | right wrist ms (0.5-7.5 s) | poses: gaps >60 ms before 6 s, 6-12 s | finger following rms deg in 0.5-3 s')
for r in ['221808','222747','223725','225250']+NOON+X41+H1F+SUC:
    o=rec(r); n=min(len(o['cmd']),375); c=o['cmd']; q=o['joints'][:,14:]; w=o['wrist']; ok=np.abs(w[:n,0,3:]).sum(1)>0
    p=o['poses']; p=p[(p[:,0]!=0)&(np.abs(p[:,5:]).sum(1)>0)]; t0=o['stamps'][0,0]-o['meta']['t0']; t=(p[:,0]-t0)/1e9; dt=np.diff(t); g=lambda a,b: ['%.0f ms at %.1f s'%(1e3*d,x) for x,d in zip(t[:-1],dt) if a<=x<b and d>.06]
    e=np.degrees(np.sqrt(((c[25:148,14:]-o['joints'][27:150,14:])**2).mean()))
    print(r,'%s@%d'%(o['meta']['policy']['run'],o['meta']['policy']['iteration']),'%4.0f | %4.0f | %4.0f |'%(lag(c[:,14:],q,25,n-2),lag(c[:,:3],w[:,0,:3],25,n-2),lag(c[:,7:10],w[:,1,:3],25,n-2)),g(0,6),g(6,12),'| %.2f'%e)
