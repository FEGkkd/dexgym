# after letting go: height of the block's left and right end against the robot's own, and the force and torque the springs needed before
import sys,numpy as np,glob,os; from scipy.spatial.transform import Rotation as Rot
R='/DATA/dexgym/wristobs/tmp/rep2/'; S='code/artifacts/cube_new1/sim2sim/'+sys.argv[1]+'/'; B='code/artifacts/cube_new1/deploy/new1_s_39000_low.npz'; b=np.load(B); w=b['wrist_ref']; W=b['world_from_reference'].astype(float)
road={r:np.load(R+r+'_cube.npy') for r in 'GH'}
def ends(c,i):  # left, right end in world axes, mm; left = the end nearer the left hand (reference frame i-9)
    A=Rot.from_quat(c[3:7]).as_matrix()[:,2]; g=max(i-9,0); s=np.sign((w[g,0,:3]-w[g,1,:3])@A); return [1e3*(W[:3,:3]@(c[:3]+k*s*.05*A)) for k in (1,-1)]
for t in sorted({int(os.path.basename(d).split('_')[0][1:]) for d in glob.glob(S+'p*_*_*')}):
    rows=[];F=[]
    for d in sorted(glob.glob(S+f'p{t}_*_*')):
        if not os.path.exists(d+'/hands.npz'): continue
        r=d[-1]; h=np.load(d+'/hands.npz')['cube']; c=road[r]; n=len(h); F.append(np.load(d+'/pull.npy')[:480] if n>=480 else np.pad(np.load(d+'/pull.npy'),((0,480-n),(0,0)),constant_values=np.nan)); x=[]
        for i in (400,410,420,430,440,460):
            if i>=n: x+=[np.nan]*3; continue
            a,q=ends(h[i],i),ends(c[min(i+2,len(c)-1)],i); x+=[a[0][2]-q[0][2],a[1][2]-q[1][2],np.degrees((Rot.from_quat(h[i,3:7]).inv()*Rot.from_quat(c[min(i+2,len(c)-1),3:7])).magnitude())]
        rows.append(x)
    rows=np.array(rows); print(f'let go at {t/50:.1f} s, {len(rows)} runs: simulated minus robot height mm (left, right) and angle deg, median'); print('   '+' | '.join('%.1f s %+.0f %+.0f %.0f'%(i/50,*np.nanmedian(rows[:,3*k:3*k+3],0)) for k,i in enumerate((400,410,420,430,440,460))))
    if t==480:
        F=np.array(F); print('spring force N up and size, torque Nm size (median over runs) while drawn all the way:')
        for a in range(0,480,25): f=np.nanmean(F[:,a:a+25],1); print('  %.1f-%.1f s: up %+.2f size %.2f | torque %.4f [%s]'%(a/50,a/50+.5,np.nanmedian(f[:,2]),np.nanmedian(np.linalg.norm(f[:,:3],axis=1)),np.nanmedian(np.linalg.norm(f[:,3:],axis=1)),' '.join('%.3f'%v for v in np.nanmedian(f[:,3:],0))))
