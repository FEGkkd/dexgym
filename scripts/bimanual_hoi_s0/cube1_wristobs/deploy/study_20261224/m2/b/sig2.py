# MuJoCo runs against the robot at the same points
from simturn import *; from collections import defaultdict
sys.argv=[sys.argv[0]]+sys.argv[1:]; Wm=WR[:3,:3]; pts=[(0,150,'rx 3.0'),(0,180,'rx 3.6'),(2,170,'rz 3.4'),(2,185,'rz 3.7'),(2,195,'rz 3.9'),(3,195,'x 3.9'),(5,205,'z 4.1'),(3,210,'x 4.2'),(2,225,'rz 4.5'),(2,250,'rz 5.0'),(2,275,'rz 5.5')]
print(' '*24,' '.join('%7s'%p[2] for p in pts)); print('robot lag / no lag: see sig.py'); G=defaultdict(list)
for _,n,h in loadg(sys.argv[1:]):
    c=h['cube']
    if len(c)<280: continue
    g2=g[:len(c)]; e=np.degrees((R.from_quat(oref[g2,3:7]).inv()*R.from_quat(c[:,3:])).as_rotvec()); p=1e3*(c[:,:3]-oref[g2,:3])@Wm.T; X=np.c_[e,p]; G[n.split('__')[0],'lag' if e[275,2]<-30 else 'ok'].append([X[k-1:k+2,j].mean() for j,k,_ in pts])
for k,v in sorted(G.items()): print(('%s %s %d'%(*k,len(v))).ljust(24),' '.join('%7.0f'%x for x in np.median(v,0)))
