# how far each hand really stands from its computed place, along the line between thumb and opposite finger, measured with the block they both hold (six robot runs); block position errors cancel between the two hands
import numpy as np,json,pickle,sys,mujoco as mj
sys.path.insert(0,'/home/ubuntu/dexgym/tools/pose_policy'); import pose_core as C
O='/home/ubuntu/.local/state/dex-sim2real/pose_runs/'; m=mj.MjModel.from_xml_path('/home/ubuntu/dexgym/tools/s0_sim2sim_lab_20261218/lab.xml'); D=mj.MjData(m); N=[mj.mj_id2name(m,mj.mjtObj.mjOBJ_JOINT,i) for i in range(m.njnt)]
adr=[m.jnt_qposadr[N.index(x)] for x in [f'Joint{k+1}_L' for k in range(7)]+[f'Joint{k+1}_R' for k in range(7)]]
AX=np.array([[-1,0,0],[1,0,0],[0,-1,0],[0,1,0],[0,0,-1],[0,0,1]],float); PAIR={'l':('T','RM'),'r':('T','FM')}
for lo,hi in ((4,16),(16,26)):
    print(f'ticks {4*lo}-{4*hi}')
    for r in ('20261223T204056','20261223T210247','20261223T221808','20261223T222747','20261223T223725','20261223T225250'):
        d=O+r+'/'; meta=json.load(open(d+'meta.json')); cal=json.load(open(f'/home/ubuntu/hoi_ws/calibrations/d435_robot/profiles/{meta["calibration"]}/calibration.json')); X=np.array(cal['T_simworld_camera']); J=np.load(d+'joints.npy'); st=np.load(d+'stamps.npy'); po=np.load(d+'poses.npy'); po=po[po[:,0]!=0]; cmd=np.load(d+'cmd.npy'); R=pickle.load(open(f'sq_{r}.pkl','rb'))
        out=[]; W3=[]
        for h,hb in (('l','l_wrist'),('r','r_wrist')):
            V=[];SUM=[];DW=[]
            for a in range(lo,hi):
                k=4*a; row=R['robot'][a]; t=st[k,0]; t=t if t<1e12 else t-meta['t0']; B=X@C.mat(po[int(np.argmin(abs(po[:,0]-t))),2:9]); D.qpos[adr]=J[k,:14]; mj.mj_kinematics(m,D); Rw=D.xmat[m.body(hb).id].reshape(3,3)
                th=row[h+'T']; opp=[row[h+f] for f in PAIR[h][1] if row[h+f][1]==(th[1]^1)]
                if not opp: continue
                o=min(opp,key=lambda x: x[0]); s=(o[0]-th[0])/2; dirw=B[:3,:3]@AX[th[1]]   # computed thumb inside the block: the hand really stands further out on the thumb side
                DW.append(s*dirw); V.append(s*Rw.T@dirw); SUM.append(o[0]+th[0])
            if len(V)<3: out.append(f'{h}: too few'); W3.append(None); continue
            W3.append(np.median(DW,0)); out.append(f'{h}: gap minus block %5.1f mm, hand off %5.1f mm, in its wrist frame %s, world %s (%d)'%(np.median(SUM),np.linalg.norm(np.median(V,0)),np.median(V,0).round(1),W3[-1].round(1),len(V)))
        rel=(W3[0]-W3[1]).round(1) if W3[0] is not None and W3[1] is not None else None
        print(' ',r[9:],' | '.join(out),'| left minus right, world',rel)
    e=[]
print('command minus angle, deg, ticks 16-64 (robot | lab with the same commands)')
F=['TH','FF','MF','RF','LF']
for r,L in zip(('20261223T204056','20261223T210247','20261223T221808','20261223T222747','20261223T223725','20261223T225250'),'ABCDEF'):
    d=O+r+'/'; J=np.load(d+'joints.npy'); cmd=np.load(d+'cmd.npy'); z=np.load(f'hands/zero1/z+0_{L}/hands.npz')['hands']; a=np.degrees(np.median(cmd[16:64,14:54]-J[17:65,14:54],0)).reshape(2,5,4); b=np.degrees(np.median(z[16:64,:40]-z[17:65,40:],0)).reshape(2,5,4)
    print(' ',L,' '.join('%s%s %s|%s'%('lr'[h],F[f],a[h,f,[0,2,3]].round(1).tolist(),b[h,f,[0,2,3]].round(1).tolist()) for h,f in ((0,0),(0,3),(0,2),(1,0),(1,1))))
