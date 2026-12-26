# who turns the block: reference motion of block in each hand, simulated finger forces (median over good runs / the lag runs)
from simturn import *
T=list(range(170,300,6)); W3=WR[:3,:3]
def cum(q): d=(R.from_quat(q[:-1]).inv()*R.from_quat(q[1:])).as_rotvec(degrees=True); return np.r_[np.zeros((1,3)),np.cumsum(d,0)]
print('time'.ljust(22),' '.join('%5.2f'%(t/50) for t in T))
for h,H in enumerate('LR'):
    rel=(R.from_quat(wref[:,h,3:]).inv()*R.from_quat(oref[:,3:7])).as_quat(); c=cum(rel)[g]
    print(('ref block turn in '+H+' z').ljust(22),' '.join('%5.0f'%(c[t,2]-c[170,2]) for t in T))
c=cum(oref[:,3:7])[g]; print('ref block turn world z'.ljust(22),' '.join('%5.0f'%(c[t,2]-c[170,2]) for t in T))
ax=[W3@R.from_quat(oref[g[t],3:7]).as_matrix()[:,2] for t in T]; print('long axis world x/y/z'); [print(' '*22,' '.join('%5.2f'%a[k] for a in ax)) for k in range(3)]
for h,H in enumerate('LR'):
    p=1e3*(wref[g,h,:3]-oref[g,:3])@W3.T
    for k in range(3): print(('ref %s wrist-block %s'%(H,'xyz'[k])).ljust(22),' '.join('%5.0f'%p[t,k] for t in T))
    v=1e3*wref[g,h,:3]@W3.T; print(('ref %s wrist z'%H).ljust(22),' '.join('%5.0f'%(v[t,2]-v[170,2]) for t in T))
v=1e3*oref[g,:3]@W3.T; print('ref block z'.ljust(22),' '.join('%5.0f'%(v[t,2]-v[170,2]) for t in T))
L=loadg(['e_new1_s_39000_x0.7_32','e_new1_s_39000_x1_32']); z=[zerr(h['cube']) for a,n,h in L]; bad=[i for i in range(len(L)) if len(z[i])>275 and z[i][275]<-20]; good=[i for i in range(len(L)) if i not in bad and len(z[i])>300]
nm=[f'{x}_{f}' for x in 'LR' for f in ('thumb','index','middle','ring','little')]+['palms']
for lab,I in (('good n=%d'%len(good),good),('lag n=%d'%len(bad),bad)):
    print('sim force N',lab)
    for k in range(11): print(nm[k].ljust(22),' '.join('%5.1f'%np.mean([L[i][2]['force'][t-2:t+3,k].mean() for i in I]) for t in T))
print('q_ref + squeeze at these frames (deg)'); 
for j in range(40): print(J[j].ljust(22),' '.join('%5.0f'%np.degrees(qref[g[t]][j]) for t in T))
