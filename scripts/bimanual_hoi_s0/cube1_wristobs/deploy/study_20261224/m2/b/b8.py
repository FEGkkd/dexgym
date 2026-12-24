# raw localizer poses (60 Hz): turn between consecutive pictures; are fast changes the block or the localizer?
from b1 import *
cal=json.loads((RUNS/'cal.json').read_text()); g_=C.Geometry(B0,cal); ref=C.mat(B0.d['object_ref'][0]); sym=[np.block([[np.asarray(s)[:3,:3],np.zeros((3,1))],[np.zeros((1,3)),1]]) for s in C.box_rotations()]
def raw(r):
    run=[p for p in RUNS.iterdir() if p.name.endswith(r)][0]; meta=O[r]['meta']; P=np.load(run/'poses.npy'); P=P[(P[:,0]!=0)&(np.abs(P[:,5:]).sum(1)>0)]; t=P[:,0]/1e9
    x=[g_.reference_camera@C.mat(p) for p in P[:,2:]]; s=min(sym,key=lambda s: C.angle((C.inv(ref)@x[8]@s)[:3,:3])); X=np.array([C.pose7(k@s) for k in x]); return t,X,P
if __name__=='__main__':
    t,X,P=raw(LAG[0]); print(P.shape,P[:3],t[:4],np.median(np.diff(t)))
    for (a,b,lab_) in ((2.4,2.9,'2.4-2.9'),(3.6,4.5,'3.6-4.5'),(5.2,5.7,'5.2-5.7')):
        print('window',lab_,'s: largest turn between two pictures (deg), number of steps >8 deg, gaps >50 ms, longest gap ms')
        for r in LAG+NO:
            t,X,P=raw(r); m=(t>a)&(t<b); q=R.from_quat(X[m,3:]); d=np.degrees((q[1:]*q[:-1].inv()).magnitude()); dt=np.diff(t[m])*1e3; k=np.argsort(-d)[:3]; print(' ',r,'L' if r in LAG else 'N','%.0f'%d.max(),(d>8).sum(),(dt>50).sum(),'%.0f'%dt.max(),' at',' '.join('%.2f s (%.0f deg, %.0f ms)'%(t[m][i],d[i],dt[i]) for i in k))
    # absolute turn of the block, own axes x (tilt) for four runs, picture by picture 2.45-2.8 s
    for r in (LAG[1],LAG[5],NO[0],NO[3]):
        t,X,P=raw(r); m=(t>2.46)&(t<2.78); gg=np.clip(t[m]*50-9,0,704); i=gg.astype(int); e=np.degrees((R.from_quat(oref[i,3:7]).inv()*R.from_quat(X[m,3:])).as_rotvec()); print(r,'x error',' '.join('%.0f'%v for v in e[:,0]))
        m=(t>3.95)&(t<4.4); 
        base=R.from_quat(oref[180,3:7]); e=np.degrees((base.inv()*R.from_quat(X[m,3:])).as_rotvec()); print('      turn z against ref frame 180, 3.95-4.40',' '.join('%.0f'%v for v in e[:,2]))
