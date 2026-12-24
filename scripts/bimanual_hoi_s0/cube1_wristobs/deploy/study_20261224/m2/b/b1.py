import sys; sys.path.insert(0,'/DATA/dexgym/wristobs/tmp/m2'); from lib import *; from q4 import blk
LAG='163822 164134 164342 172811 173151 175227 175429'.split(); NO='130614 130909 164458 164723 175638'.split()
O={r:rec(r) for r in LAG+NO}
def rot(o,lat=0):
    b,ok=blk(o); n=len(b); g=np.minimum(np.maximum(np.arange(n)-9-lat,0),704); e=np.degrees((R.from_quat(oref[g,3:7]).inv()*R.from_quat(b[:,3:])).as_rotvec()); p=1e3*(b[:,:3]-oref[g,:3])@WR[:3,:3].T; return e,p,ok
if __name__=='__main__':
    for d in LAG+NO: o=O[d]; print(d,len(o['cmd']),o['meta']['policy'], list(o['meta'])[:40] if d==LAG[0] else '')
    T=np.arange(100,460,12)
    print('norm err deg'); print(' '*8,' '.join('%4.1f'%(t/50) for t in T))
    for r in LAG+NO:
        e,p,ok=rot(O[r]); print(r,'L' if r in LAG else 'N',' '.join('%4.0f'%np.linalg.norm(e[t-1:t+2].mean(0)) for t in T))
    for k in range(3):
        print('axis','xyz'[k])
        for r in LAG+NO:
            e,p,ok=rot(O[r]); print(r,'L' if r in LAG else 'N',' '.join('%4.0f'%e[t-1:t+2,k].mean() for t in T))
