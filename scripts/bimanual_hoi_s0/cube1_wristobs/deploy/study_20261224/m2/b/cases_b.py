# cases.py OUT.json UNTIL GRIP SEED0 NSEEDS name='{json}' ...: the exam's robots (exam_robot.sh) with one more change per variant; "mul" {key: factor} multiplies lists, "add40" {index: deg} adds to the finger zeros
import sys,os,json,subprocess,numpy as np
D='/DATA/dexgym/wristobs/code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy'; out,until,grip,seed0,ns=sys.argv[1:6]
FR=[round(max(x,.6)*1.35,2) for x in json.load(open(D+'/measured_hand.json'))['friction_deg']]; kv=json.loads('['+open(D+'/finger_kv.txt').read()+']')
env=dict(os.environ,ARM_ADD='0.6,4.2,-0.2,-1.6,-0.3,-1.5',GRIP=grip,LITTLE='0.06,15',BAND_DEG='11.46',GROUPS='corr',SEED0=seed0,EXTRA=json.dumps(dict(skin=[.1,3],truth=1,hkv=kv,hfric=FR)))
J=json.loads(subprocess.run([sys.executable,D+'/gap_draw.py','closed','artifacts/cube_new1/deploy/new1_s_39000_low.npz',ns],env=env,check=True,capture_output=True,text=True).stdout); A=[]
for v in sys.argv[6:]:
    n,x=v.split('=',1); x=json.loads(x)
    for j in J:
        k=dict(j,until=int(until),name=f'{n}__{j["name"]}'); y=dict(x)
        for q,f in y.pop('mul',{}).items(): k[q]=(np.array(k[q])*np.array(f)).round(4).tolist()
        if 'rep' in y:     # "rep": [run letters, pull until control]: the robot's recorded commands from its own start pose; the block follows its recorded path until then
            H='/DATA/dexgym/wristobs/tmp/m2/b/rep/'; rs,pu=y.pop('rep'); r=rs[J.index(j)%len(rs)]; k.pop('correct',None); k.update(noise=0,cal_mm=0,cal_deg=0,start=json.load(open(H+'starts.json'))[r],replay=H+r+'.npy',name=k['name']+'_'+r)
            if pu: k['pull']=[H+r+'_cube.npy',2,pu]
        if 'fr' in y: fr=y.pop('fr'); k['mu']=round(k['mu']*fr,3); k['by_name']={a:[round(u*fr,3),t] for a,(u,t) in k['by_name'].items()}
        if 'arm' in y: k['arm_mm']=(np.array(k['arm_mm'])+np.array(y.pop('arm')).reshape(2,3)).round(2).tolist()
        z=np.array(k['zero'],float)
        for i,d in y.pop('add40',{}).items(): z[int(i)]+=d
        k['zero']=z.round(2).tolist(); k.update(y); A.append(k)
json.dump(A,open(out,'w')); print(len(A),'cases')
