# liftvid.py still|video : the right end of the block lifting at 7.7-8.2 s, redrawn from the recorded joint angles and the located block (no camera pictures kept): run 1 (stays), run 5 (lifts), simulation; side view and robot view
import os,sys,json,glob; os.environ.setdefault("MUJOCO_GL","egl"); os.chdir("/DATA/dexgym/wristobs/tmp/m2")
import numpy as np,subprocess,mujoco as mj; from PIL import Image,ImageDraw,ImageFont; from pathlib import Path; from scipy.spatial.transform import Slerp
src=open('phase46.py').read(); exec(src[:src.index('def paths')]); WW="/DATA/dexgym/wristobs/"
cor=json.load(open(W+"flip/runs/pose_input.json"))["correction"]; Zr=np.radians(cor["zero_deg"]); off=np.array(cor["hands_mm"])/1000
m=mj.MjModel.from_xml_path("/DATA/dexgym/easy3/screen/home/dexgym/tools/s0_sim2sim_lab_20261218/lab.xml"); d=mj.MjData(m); PW,PH=640,430; m.vis.global_.offwidth,m.vis.global_.offheight=PW,PH; m.vis.quality.offsamples=8; REN=mj.Renderer(m,PH,PW)
N=[mj.mj_id2name(m,mj.mjtObj.mjOBJ_JOINT,i) for i in range(m.njnt)]; adr=np.array([m.jnt_qposadr[N.index(x)] for x in [f"Joint{k+1}_L" for k in range(7)]+[f"Joint{k+1}_R" for k in range(7)]+[x for x in N if x.startswith("l_")]+[x for x in N if x.startswith("r_")]]); cq=m.jnt_qposadr[N.index("cube1_free")]; cb=m.jnt_bodyid[N.index("cube1_free")]
def under(b,r):
    while b>0:
        if b==r: return True
        b=m.body_parentid[b]
    return False
wb=[m.body('l_wrist').id,m.body('r_wrist').id]; sub=[np.array([g for g in range(m.ngeom) if under(m.geom_bodyid[g],w)]) for w in wb]; bn=lambda g:m.body(m.geom_bodyid[g]).name; tips={g for g in range(m.ngeom) if (mj.mj_id2name(m,mj.mjtObj.mjOBJ_GEOM,g) or "").startswith("r_finger2_")}; RL={int(m.geom_bodyid[g]) for g in tips}
opt=mj.MjvOption(); opt.geomgroup[:]=[1,1,0,0,1,1]; opt.sitegroup[:]=0; hg=set(np.concatenate(sub))
for g in range(m.ngeom):
    if m.geom_bodyid[g]==cb or (m.geom_bodyid[g] and g not in hg): m.geom_rgba[g]=0; m.geom_matid[g]=-1
    elif int(m.geom_bodyid[g]) in RL: m.geom_rgba[g]=[.95,.1,.45,1]; m.geom_matid[g]=-1
    elif g in set(sub[1]): m.geom_rgba[g]=[.62,.66,.72,1]; m.geom_matid[g]=-1
    elif g in set(sub[0]): m.geom_rgba[g]=[.82,.84,.87,1]; m.geom_matid[g]=-1
wr=np.asarray(b.d["world_from_reference"],float); RF=[wr@C.mat(ref[max(0,k-9)]) for k in range(700)]
def rob(r):
    run=Path(W+"flip/runs/"+r); t0=json.loads((run/"meta.json").read_text())["t0"]; P=np.load(run/"poses.npy"); P=P[P[:,0]!=0]; T=P[:,0]/1e9; st=(np.load(run/"stamps.npy")[:714,0]-t0)/1e9; J=np.load(run/"joints.npy")[:700]
    x=[g0.reference_camera@C.mat(p) for p in P[:,2:]]; s=min(sym,key=lambda s:C.angle((IR[0]@x[8]@s)[:3,:3])); return J[:,:14],J[:,14:]+Zr,np.stack([wr@x[min(np.searchsorted(T,t),len(x)-1)]@s for t in st[:700]]),off
ARM={}
def simu(f):   # true finger angles and true place of the arms (the encoders and the nominal base are both a little wrong in the simulated robot, as on the real one)
    z=np.load(f); h=z["hands"]; c=z["cube"]; a=np.load(os.path.dirname(f)+"/arms.npy"); k0=np.linspace(0,len(a)-1,len(c)+1).astype(int)[1:]; M=[C.mat(p) for p in c]; s=min(sym,key=lambda s:C.angle((IR[0]@M[5]@s)[:3,:3])); D=os.path.dirname(f); J=ARM.setdefault(os.path.dirname(D),{j["name"]:j.get("arm_mm") for j in json.load(open(W+"why/"+os.path.basename(os.path.dirname(D))+".json"))}); return a[k0[:700],14:28],np.load(D+"/truth.npy")[:700,:40],np.stack([wr@x@s for x in M[:700]]),np.array(J[os.path.basename(D)] or np.zeros((2,3)))/1000
g0=C.Geometry(b,cal)
H=np.array([.024975,.024975,.049935]); COL=np.array([[.85,.2,.2],[.9,.55,.1],[.2,.45,.85],[.25,.65,.35],[.95,.85,.2],[.92,.92,.92]])
def box(sc,X,h,rgba):
    n=sc.geoms[sc.ngeom]; mj.mjv_initGeom(n,mj.mjtGeom.mjGEOM_BOX,h,X[:3,3],X[:3,:3].ravel(),np.array(rgba,np.float32)); sc.ngeom+=1
def edges(sc,X,rgba):
    for a in range(3):
        o=[i for i in range(3) if i!=a]
        for u in (-1,1):
            for v in (-1,1):
                p=np.zeros(3); p[o[0]]=u*H[o[0]]; p[o[1]]=v*H[o[1]]; q=p.copy(); p[a]=-H[a]; q[a]=H[a]; n=sc.geoms[sc.ngeom]; mj.mjv_initGeom(n,mj.mjtGeom.mjGEOM_CAPSULE,np.zeros(3),np.zeros(3),np.zeros(9),np.array(rgba,np.float32)); mj.mjv_connector(n,mj.mjtGeom.mjGEOM_CAPSULE,.0009,X[:3,:3]@p+X[:3,3],X[:3,:3]@q+X[:3,3]); sc.ngeom+=1
def interp(S,t):
    k=min(int(t*50),698); f=t*50-k; A,Q,M,o=S; X=M[k].copy(); X[:3,3]=(1-f)*M[k][:3,3]+f*M[k+1][:3,3]; X[:3,:3]=Slerp([0,1],Rot.from_matrix(np.stack([M[k][:3,:3],M[k+1][:3,:3]])))(f).as_matrix(); return (1-f)*A[k]+f*A[k+1],(1-f)*Q[k]+f*Q[k+1],X,o,RF[k]
def draw(S,t,view):
    a,q,X,o,R=interp(S,t); d.qpos[adr]=np.r_[a,q]; mj.mj_kinematics(m,d); mj.mj_comPos(m,d); mj.mj_camlight(m,d)
    for i in (0,1): d.geom_xpos[sub[i]]+=o[i]
    cam=mj.MjvCamera(); cam.lookat[:]=RF[395][:3,3]+.022*RF[395][:3,2]-np.array([0,0,.008]); cam.distance,cam.azimuth,cam.elevation=view; REN.update_scene(d,camera=cam,scene_option=opt); sc=REN.scene
    for f in range(6):
        n=np.zeros(3); n[f//2]=1-2*(f%2); sz=H.copy(); sz[f//2]=.0004; Y=X.copy(); Y[:3,3]=X[:3,:3]@(n*(H-.0004))+X[:3,3]; box(sc,Y,sz,np.r_[COL[f],1])
    edges(sc,R,[.1,.9,.2,1]); up=lambda Z,s:(Z[:3,:3]@[0,0,s*H[2]]+Z[:3,3])[2]*1000; return REN.render().copy(),up(X,1)-up(R,1),up(X,-1)-up(R,-1)
F=lambda s:ImageFont.truetype('/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc',s)
if __name__=="__main__":
    r1,r5,r6=rob("20261225T131022"),rob("20261225T131628"),rob("20261225T131755"); u=RF[395][:3,2]; az=np.degrees(np.arctan2(u[1],u[0])); print("long axis in the world at 7.9 s",u.round(2),"azimuth %.0f"%az)
    fs=sorted(glob.glob(WW+"code/artifacts/cube_new1/sim2sim/my_mjw_*/fc_46000__*/hands.npz")); sims=simu(fs[3])
    if sys.argv[1]=="still":
        V=[(.42,az+90,-8),(.42,az-90,-8),(.42,az+90,-45),(.42,az-90,-45)]; im=Image.new("RGB",(PW*3,PH*4))
        for i,v in enumerate(V):
            for j,S in enumerate((r1,r5,sims)): p,x,y=draw(S,8.1,v); im.paste(Image.fromarray(p),(j*PW,i*PH)); print(i,j,"right end %.0f left end %.0f"%(x,y))
        im.save("/DATA/dexgym/wristobs/tmp/m2/lift_still.png")
        for n,S in (("run1",r1),("run5",r5),("run6",r6),("sim",sims)): print(n,"right end, left end mm above the reference",[(t,*[round(v) for v in draw(S,t,V[0])[1:]]) for t in (7.4,7.7,8.,8.2,8.4,8.6,9.)])
    else:
        sys.path.insert(0,W+"m3/a"); os.chdir(W+"m3/a"); import gap as GP
        CO=[("实机第 1 次（没翘）",r1),("实机第 5 次（翘起）",r5),("仿真，同一个策略",sims)]; V=[(.30,az+90,-18),(.30,az-90,2)]; t0,t1,slow,fps=7.2,8.5,8,30; K0=np.arange(355,446); Q7=lambda M:np.r_[(np.linalg.inv(wr)@M)[:3,3],Rot.from_matrix((np.linalg.inv(wr)@M)[:3,:3]).as_quat()]
        G=[]
        for _,S in CO:
            g=[GP.gaps(S[0][k],S[1][k],Q7(S[2][k]),S[3]*1000) for k in K0]; G.append(np.array([np.r_[x[0][6],x[1][6]] for x in g]))
        def where(j,t):
            x=G[j][int(np.clip(round(t*50)-K0[0],0,len(K0)-1))]; p=x[1:]; f="底面" if p[0]>23 and p[1]<20 else "下棱" if p[0]>20 and p[1]>20 else "远侧面" if p[1]>23 else "别处"; return f"{f}，"+("贴着" if x[0]<1.5 else f"隔 {x[0]:.0f} 毫米"),f=="下棱" and x[0]<1.5
        big,mid,sm=F(34),F(27),F(24); HD=64; FT=130; out=None; HH=HD+2*PH+FT; HH+=HH%2
        if sys.argv[1]=="video": out=subprocess.Popen(['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{3*PW}x{HH}','-r',str(fps),'-i','-','-c:v','libx264','-threads','4','-preset','medium','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart','lift.mp4'],stdin=subprocess.PIPE,cwd=W+"m2")
        TT=np.arange(t0,t1,1/fps/slow) if out else [7.3,7.5,7.6,7.7,7.9,8.1]
        for n,t in enumerate(TT):
            im=Image.new("RGB",(3*PW,HH),(255,255,255)); D=ImageDraw.Draw(im)
            for j,(name,S) in enumerate(CO):
                for i,v in enumerate(V): p,up,_=draw(S,t,v); im.paste(Image.fromarray(p),(j*PW,HD+i*PH))
                D.text((j*PW+14,12),name,font=big,fill=(20,20,20)); wt,bad=where(j,t); y=HD+2*PH+10
                D.text((j*PW+14,y),f"右端比参考{chr(39640) if up>=0 else chr(20302)} {abs(up):.0f} 毫米",font=mid,fill=(200,30,30) if up>10 else (20,20,20)); D.text((j*PW+14,y+42),f"食指对着{wt}",font=mid,fill=(200,30,30) if bad else (20,20,20))
                if j: D.line((j*PW,0,j*PW,HH),fill=(255,255,255),width=4)
            D.rectangle((3*PW-140,HD+8,3*PW-8,HD+50),fill=(0,0,0)); D.text((3*PW-130,HD+13),f"{t:.2f} 秒",font=mid,fill=(255,255,255)); D.text((14,HD+8),"从机器人这边看",font=sm,fill=(255,255,255),stroke_width=2,stroke_fill=(0,0,0)); D.text((14,HD+PH+8),"从对面看",font=sm,fill=(255,255,255),stroke_width=2,stroke_fill=(0,0,0))
            D.text((14,HD+2*PH+94),"粉色：右手食指。绿框：参考里方块该在的位置。画面按关节读数和定位结果重画，慢放 8 倍",font=F(21),fill=(90,90,90))
            if out: out.stdin.write(im.tobytes())
            else: im.save(W+f"m2/lift_f{n}.png")
        if out: out.stdin.close(); print("video",out.wait(),len(TT))
