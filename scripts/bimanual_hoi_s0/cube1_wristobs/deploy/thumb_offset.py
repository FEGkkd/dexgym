# offset of the real thumb nails against the model drawn from the recorded joint angles, all pictures of a run
import numpy as np,json,glob,pickle,cv2,mujoco as mj,sys
run,picdir=sys.argv[1:3]; O='/home/ubuntu/.local/state/dex-sim2real/pose_runs/'+run; meta=json.load(open(O+'/meta.json')); cal=json.load(open(f'/home/ubuntu/hoi_ws/calibrations/d435_robot/profiles/{meta["calibration"]}/calibration.json'))
J=np.load(O+'/joints.npy'); st=np.load(O+'/stamps.npy'); n=int((np.load(O+'/info.npy')[:,0]>0).sum()); P=[]
for f in sorted(glob.glob(picdir+'/*.pkl')): P+=[(x['t'],x['jpg']) for x in pickle.load(open(f,'rb')) if x.get('jpg') is not None and st[0,0]<=x['t']<=st[n-1,0]]
m=mj.MjModel.from_xml_path('/home/ubuntu/dexgym/tools/s0_sim2sim_lab_20261218/lab.xml'); d=mj.MjData(m); N=[mj.mj_id2name(m,mj.mjtObj.mjOBJ_JOINT,i) for i in range(m.njnt)]
adr=[m.jnt_qposadr[N.index(x)] for x in [f'Joint{k+1}_L' for k in range(7)]+[f'Joint{k+1}_R' for k in range(7)]+[x for x in N if x.startswith('l_')]+[x for x in N if x.startswith('r_')]]
img=cv2.imdecode(np.asarray(P[0][1]),1); H,W=img.shape[:2]; f=H/480; K=np.array(cal['camera']['K']); fx,fy,cx,cy=K[0,0]*f,K[1,1]*f,(K[0,2]-424)*f+W/2,(K[1,2]-240)*f+H/2; X=np.array(cal['T_simworld_camera']); R={'l':[],'r':[]}
for t,j in P[::2]:
    img=cv2.imdecode(np.asarray(j),1); hsv=cv2.cvtColor(img,cv2.COLOR_BGR2HSV).astype(int); a=np.array([np.interp(t,st[:n,0],J[:n,c]) for c in range(54)]); d.qpos[adr]=a; mj.mj_kinematics(m,d)
    for s in 'lr':
        g=m.geom(f'{s}_thumb_metal_nail').id; k=m.geom_dataid[g]; v=m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k]+m.mesh_vertnum[k]]@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]; p=(v-X[:3,3])@X[:3,:3]; u=np.c_[fx*p[:,0]/p[:,2]+cx,fy*p[:,1]/p[:,2]+cy]; c=u.mean(0); z=p[:,2].mean()
        nz=(d.geom_xmat[g].reshape(3,3)); y0,x0=int(c[1])-16,int(c[0])-16
        if x0<0 or y0<0: continue
        w=hsv[y0:y0+33,x0:x0+33]; mask=((w[...,1]<75)&(w[...,2]>55)&(w[...,2]<=255)).astype(np.uint8); q,lab,stt,ce=cv2.connectedComponentsWithStats(mask); b=[i for i in range(1,q) if 12<=stt[i,4]<=260 and stt[i,0]>0 and stt[i,1]>0 and stt[i,0]+stt[i,2]<33 and stt[i,1]+stt[i,3]<33]
        if not b: continue
        i=max(b,key=lambda i: stt[i,4]); R[s].append(np.r_[(t-st[0,0])/2e7,(ce[i]+[x0,y0]-c)*1e3*z/fx,stt[i,4]])
for s,v in R.items():
    v=np.array(v); 
    if len(v)<5: print(run,s,'too few',len(v)); continue
    print(run,{'l':'left','r':'right'}[s],'thumb nail, pictures',len(v),'real minus model, mm to the right / down in the picture: median',np.median(v[:,1:3],0).round(1),'quartiles',np.percentile(v[:,1:3],[25,75],axis=0).round(1).tolist(),'| ticks 0-90',np.median(v[v[:,0]<90,1:3],0).round(1),'100-240',np.median(v[(v[:,0]>100)&(v[:,0]<240),1:3],0).round(1))
