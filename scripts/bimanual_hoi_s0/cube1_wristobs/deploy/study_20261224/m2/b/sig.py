from b1 import *
Wm=WR[:3,:3]; pts=[(0,30,'rx 3.0'),(0,36,'rx 3.6'),(2,34,'rz 3.4'),(2,37,'rz 3.7'),(2,39,'rz 3.9'),(3,39,'x 3.9'),(5,41,'z 4.1'),(3,42,'x 4.2'),(1,41,'ry 4.1'),(2,45,'rz 4.5'),(2,50,'rz 5.0'),(2,55,'rz 5.5')]
def robf(r,k):
    o=O[r]; b,_=blk(o); t=5*k; g=min(max(t-9,0),704); x=b[t+1:t+4]; ee=np.degrees((R.from_quat(oref[g,3:7]).inv()*R.from_quat(x[:,3:])).as_rotvec()).mean(0); pp=1e3*(x[:,:3]-oref[g,:3])@Wm.T; return np.r_[ee,pp.mean(0)]
RB={(r,k):robf(r,k) for r in LAG+NO for _,k,_ in pts}
print(' '*30,' '.join('%7s'%p[2] for p in pts)); 
for nm_,rs in (('robot, 7 lag runs',LAG),('robot, 5 no-lag runs',NO)): print(nm_.ljust(30),' '.join('%7.0f'%np.median([RB[r,k][j] for r in rs]) for j,k,_ in pts))
for f in sys.argv[1:]:
    z=np.load(W+f'tmp/m2/b/{f}.npz'); rec=z['rec']; m=int(z['m'])
    for i,n in enumerate(z['names']):
        x=rec[i*m:i*m+m]; al=x[:,55,-1]>0; l=al&(x[:,55,2]<-35)&(x[:,45,2]<-20); ok=al&(x[:,55,2]>-25)
        for lab_,s in (('lag',l),('ok',ok)): print((n[:24]+' '+lab_+' %d'%s.sum()).ljust(30),' '.join('%7.0f'%np.median(x[s,k,j]) if s.sum()>3 else '      -' for j,k,_ in pts))
