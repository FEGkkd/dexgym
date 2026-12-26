import sys; src=open('/tmp/claude-1000/s/019176107356/scratchpad/ma/touch.py').read(); sys.argv=['x','20261224T130614','7.7,7.8,0.05']
exec(src.split("print('fingers'")[0]); z=np.load('/tmp/claude-1000/s/019176107356/scratchpad/ma/simtouch2.npz'); W4=b['world_from_reference'].astype(float); K=list(range(25,600,5)); NS=12
def dist(q,R,p,o):
    d.qpos[adr]=q; d.qpos[cq:cq+3]=p; y=np.zeros(4); mj.mju_mat2Quat(y,R.ravel()); d.qpos[cq+3:cq+7]=y; mj.mj_kinematics(m,d); row=[]
    for f,G in enumerate(F):
        keep=d.geom_xpos[G].copy(); d.geom_xpos[G]=keep+o[f//5]; row.append(1e3*min(mj.mj_geomDistance(m,d,g,h,.08,None) for g in G for h in cg)); d.geom_xpos[G]=keep
    return row
A=np.array([[dist(np.r_[z[f'a{i}'][k],z[f'h{i}'][k,40:]+np.radians(z[f'z{i}'])],W4[:3,:3]@Rot.from_quat(z[f'c{i}'][k][3:7]).as_matrix(),W4[:3,:3]@z[f'c{i}'][k][:3]+W4[:3,3],z[f'm{i}']/1000) for k in K] for i in range(NS)])
Rb=[]
for r in ('20261224T130614','20261224T130909'):
    O=Path.home()/'.local/state/dex-sim2real/pose_runs'/r; meta=json.load(open(O/'meta.json')); J=np.load(O/'joints.npy'); st=np.load(O/'stamps.npy'); n=int((np.load(O/'info.npy')[:,0]>0).sum()); P=np.load(O/'poses.npy'); P=P[P[:,0]!=0]; row=[]
    for k in K:
        t=st[0,0]+(k+1)*2e7; q=np.array([np.interp(t,st[:n,0],J[:n,c]) for c in range(54)]); q[14:]+=Zr; j=min(max(np.searchsorted(P[:,0]+meta['t0'],t),0),len(P)-1); p=P[j,2:]; row.append(dist(q,X[:3,:3]@Rot.from_quat(p[3:7]).as_matrix(),X[:3,:3]@p[:3]+X[:3,3],[Wr@off[0],Wr@off[1]]))
    Rb.append(row)
Rb=np.array(Rb); lo,md,hi=np.percentile(A,[5,50,95],0); np.savez('/tmp/claude-1000/s/019176107356/scratchpad/ma/touch_all.npz',K=K,A=A,R=Rb)
N=['L'+x for x in 'thumb index middle ring little'.split()]+['R'+x for x in 'thumb index middle ring little'.split()]
print('fingers whose distance to the block lies outside the simulation in both runs by more than 4 mm: robot/robot sim median [5,95 %]')
for n,k in enumerate(K):
    t=[f'{N[j]} {Rb[0,n,j]:.0f}/{Rb[1,n,j]:.0f} sim {md[n,j]:.0f}[{lo[n,j]:.0f},{hi[n,j]:.0f}]' for j in range(10) if min(Rb[:,n,j])>hi[n,j]+4 or max(Rb[:,n,j])<lo[n,j]-4]
    if t: print('%.1f s'%(k/50),'; '.join(t))
