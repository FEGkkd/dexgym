# do the fingers of a hand touch each other on the robot? distances between finger pairs from the recorded joints (measured zeros in), every 0.1 s, and whether the lab lets them collide
import sys; src=open('/tmp/claude-1000/s/019176107356/scratchpad/ma/touch.py').read(); sys.argv=['x','20261224T130614','7.7,7.8,0.05']
exec(src.split("print('fingers'")[0]); n5=['thumb','index','middle','ring','little']
g0=F[0][3]; print('contype/conaffinity thumb tip',m.geom_contype[g0],m.geom_conaffinity[g0],'little tip',m.geom_contype[F[4][3]],m.geom_conaffinity[F[4][3]],'excluded pairs',m.nexclude)
for r in ('20261224T130614','20261224T130909'):
    O=Path.home()/'.local/state/dex-sim2real/pose_runs'/r; J=np.load(O/'joints.npy'); st=np.load(O/'stamps.npy'); n=int((np.load(O/'info.npy')[:,0]>0).sum()); C=np.load(O/'cmd.npy') if (O/'cmd.npy').exists() else None; print('==',r,'pairs closer than 3 mm (mm)')
    for w in np.arange(5.0,12.3,.2):
        t=st[0,0]+w*1e9; q=np.array([np.interp(t,st[:n,0],J[:n,c]) for c in range(54)]); q[14:]+=Zr; d.qpos[adr]=q; mj.mj_kinematics(m,d); o=[]
        for h in (0,5):
            for a in range(5):
                for c_ in range(a+1,5):
                    x=1e3*min(mj.mj_geomDistance(m,d,g,k,.03,None) for g in F[h+a] for k in F[h+c_])
                    if x<3: o.append(f'{"L" if h==0 else "R"} {n5[a]}-{n5[c_]} {x:.0f}')
        print('%.1f'%w,', '.join(o))
