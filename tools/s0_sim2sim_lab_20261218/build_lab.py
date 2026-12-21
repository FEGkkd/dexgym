"""Build two portable MJCF files from the frozen Marvin/Wuji model. Distances in metres."""
from pathlib import Path
import argparse, json, math, shutil, hashlib
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj
from scipy.spatial.transform import Rotation as Rot
from scipy.ndimage import gaussian_filter
from PIL import Image
ROOT=Path(__file__).resolve().parent
TEL=Path.home()/'teleop_ws/artifacts/cube1_response_v1'
NAME='dual_arm_marvin_hand22_response.xml'
TAGS=Path.home()/'dexgym/tools/s0_rgb_qz_20261216/full_a13_1217/entry/tags.npy'
C=json.loads((ROOT/'lab.json').read_text())
def fmt(x):
    if isinstance(x,str):return x
    return ' '.join(f'{z:.12g}' for z in np.ravel(x))
def node(p,kind,**attrs):
    return ET.SubElement(p,kind,{k:fmt(v) for k,v in attrs.items()})
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def material(name,rgb,s=.14,sh=.22,**kw):
    return node(asset,'material',name=name,rgba=[*rgb,1],specular=s,shininess=sh,**kw)
def geom(name,kind,pos,size,mat,solid=False,parent=None,**kw):
    return node(world if parent is None else parent,'geom',name=name,type=kind,pos=pos,size=size,
        material=mat,contype=int(solid),conaffinity=int(solid),group=1,mass=0,**kw)
def box(name,p,dim,mat,solid=False,**kw):
    return geom(name,'box',p,np.array(dim)/2,mat,solid,**kw)
def disc(name,p,r,h,mat,**kw):return geom(name,'cylinder',p,[r,h/2],mat,**kw)
def seg(name,p,q,r,mat,kind='capsule'):
    node(world,'geom',name=name,type=kind,fromto=[*p,*q],size=r,material=mat,contype=0,conaffinity=0,group=1,mass=0)
def cable(name,points,r=.003,mat='ink'):
    from scipy.interpolate import CubicSpline
    pts=np.array(points); t=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]
    samples=CubicSpline(t,pts,bc_type='natural')(np.linspace(0,t[-1],len(pts)*4))
    for i,(a,b) in enumerate(zip(samples,samples[1:])):seg(f'{name}_{i}',a,b,r,mat)
def cam(name,c,t,fov):
    v=np.subtract(c,t);v=v/np.linalg.norm(v)
    u=np.cross([0.,0.,1.],v);u/=np.linalg.norm(u)
    node(world,'camera',name=name,pos=c,xyaxes=[*u,*np.cross(v,u)],fovy=fov)
def palette():
    rng=np.random.default_rng(1812)
    def noise(s):
        n=gaussian_filter(rng.standard_normal((768,768)),s,mode='wrap')
        return n/n.std()
    # Synthesise seamless tileable surface albedos. No external photos.
    for key,hue,grain,scale in [
        ('felt',[132,133,143],12*noise(.56)+4*noise([.4,3])+2.4*noise(20),[1.25,1.25]),
        ('birch',[199,175,153],5*noise([32,2])+2*noise([82,10])+1.4*noise(1.),[1.,.6]),
        ('plaster',[207,207,214],1.6*noise(1)+1.6*noise(35),[.55,.55])]:
        rgb=np.clip(np.array(hue)+grain[...,None],0,255).astype('uint8')
        Image.fromarray(rgb).save(ROOT/'surfaces'/f'{key}.png')
        node(asset,'texture',name='tex_'+key,type='2d',file='surfaces/'+key+'.png')
        material(key,[1,1,1],.012,texture='tex_'+key,texrepeat=scale,texuniform='true')
    for k,val in dict(snow='e2e5ea',edge='c5c8d1',paper='f1f2f6',graphite='22232b',ink='17191f',
        glove='171923',pad='252833',steelcase='8d949d',rail='b1b7c1',oakedge='997c64',oakshadow='917665',
        cap='474d56',cube_grey='696d75',warm='b9a696',ceiling='343945',card='b69774',switchred='c62c21',
        hazard='f7c833',teal='4dafa8',mat_green='4a8173',soft='afb0b5',carton='bb9872',steps='825843',
        darkscreen='202735',vr='e1e3e9',wire_red='902c28',glass='435362',blackcase='292c32',
        silverbolt='a6a9af',led='fcfdff').items():
        rgb=np.array(list(bytes.fromhex(val)))/255
        spec=.035 if k in ('glove','pad','paper','graphite','cube_grey','ink','warm','ceiling','snow') else .16
        material(k,rgb,spec,.26,**({'emission':.95} if k=='led' else {}))
def robot():
    for g in world.iter('geom'):
        nm=g.get('name','')
        if nm.startswith(('l_visual_', 'r_visual_')) and 'mount' not in g.get('mesh',''):
            g.set('material','pad' if 'sensor' in g.get('mesh','') else 'glove')
            g.attrib.pop('rgba',None)
        if nm=='floor':
            g.set('material','felt');g.set('size','6 6 .03')
        if nm.startswith(('left_flange','right_flange')):g.set('material','rail')
        if g.get('group') in ('2','3') and g.get('rgba') is not None:
            g.set('rgba','0 0 0 0')
    for name,rgba in [('arm_white','.868 .889 .939 1'),('arm_silver','.58 .59 .62 1'),('aluminum','.645 .663 .69 1')]:
        a=asset.find(f"material[@name='{name}']")
        a.set('rgba',rgba);a.set('specular','.31');a.set('shininess','.38')
    # Front profile, slots and fasteners on the static extruded pedestal.
    for i,x in enumerate([-.038,-.012,.012,.038]):
        box('slot'+str(i),[x,-.0504,.616],[.004,.001,1.004],'cap')
    for z in [1.095,1.215]:
        box('brace_'+str(z),[0,-.055,z],[.119,.044,.05],'rail')
        for side in (-1,1):
            seg(f'socket_{z}_{side}',[side*.037,-.079,z],[side*.037,-.083,z],.005,'cap','cylinder')
    for n in ['top_housing','cross_mount']:
        g=world.find(f".//geom[@name='{n}']")
        g.attrib.pop('material',None)
        g.set('group','3');g.set('rgba','0 0 0 0')
    box('shoulder_bridge',[0,0,1.269],[.107,.113,.058],'aluminum')
    box('lower_plate',[0,0,1.115],[.104,.134,.042],'rail')
    for x in [-.040,.040]:
        box(f'frame{x}',[x,0,1.19],[.016,.114,.144],'aluminum')
    # Dark silicone gloves and black wrist brackets in the film.
    ac=ROOT/'assets/aprilcube/assets.xml'
    at=ET.parse(ac)
    at.find(".//material[@name='aprilcube_finish']").set('rgba','.085 .09 .11 1')
    at.write(ac,encoding='unicode')
    calibrated=mj.MjModel.from_xml_string(src.read_text())
    d=mj.MjData(calibrated);mj.mj_resetDataKeyframe(calibrated,d,calibrated.key('home').id);mj.mj_forward(calibrated,d)
    for side,sign in [('L',1),('R',-1)]:
        # Small visual service loops are rigidly local to link 7, never collision primitives.
        name='Link7_'+side
        hand=world.find(f".//body[@name='{name}']")
        frame=d.body(name)
        for n,ma,off in [(0,'ink',-.003),(1,'wire_red',.003)]:
            line=[]
            for j,t in enumerate(np.linspace(0.,1.,14)):
                xyz=[sign*(.257+.01*math.sin(np.pi*t)+off),-.427+.175*t,.924-.052*math.sin(t*math.pi)]
                line.append((np.array(xyz)-frame.xpos)@frame.xmat.reshape(3,3))
                if j:
                    node(hand,'geom',name=f'service_{side}_{n}_{j}',type='capsule',fromto=[*line[-2],*line[-1]],size=.0017,
                         mass=0,material=ma,group=1,contype=0,conaffinity=0)
        for zx in [-.026,.026]:
            for z in [1.099,1.274]:
                xx=sign*.053
                seg(f'bolt{sign}_{zx}_{z}',[xx,zx,z],[xx+sign*.004,zx,z],.004,'cap','cylinder')
    for side in [-1,1]:
        for i in range(4):
            xx=side*(.068+i*.010)
            seg(f'flange_{side}_{i}',[xx,0,1.25],[xx+side*.004,0,1.25],.053,'silverbolt' if i%2==0 else 'cap','cylinder')
def workstation():
    cfg=C['desk']
    X,Y=cfg['center_xy'];W,D,H,T=[cfg[k] for k in ('width','depth','height','thickness')]
    assert .6<H<.92 and Y+D/2<-.052 and W>1.30 and D>.58
    box('lab_table',[X,Y,H-T/2],[W,D,T],'snow',True,friction=[.58,.005,.0001],condim=3,solref=[.008,1])
    box('undertrim',[X,Y,H-T-.003],[W-.035,D-.04,.006],'edge')
    for i,x in enumerate([X-W/2+.14,X+W/2-.14]):
        box(f'tee_{i}',[x,Y,.036],[.085,.66,.045],'steelcase',True)
        box(f'upper_{i}',[x,Y,H-T-.022],[.09,.565,.043],'rail',True)
        for k,sg in enumerate([-1,1]):
            disc(f'leveller{i}_{k}',[x,Y+sg*.282,.007],.032,.014,'ink')
            box(f'endcap{i}_{k}',[x,Y+sg*.335,.035],[.086,.014,.04],'cap')
        for j,(width,dep,z1,z2,ma) in enumerate([(.08,.116,.057,.39,'steelcase'),(.071,.104,.39,H-T-.042,'rail')]):
            box(f'lift_{i}_{j}',[x,Y,(z1+z2)/2],[width,dep,z2-z1],ma,True)
        box(f'sleeve_{i}',[x,Y,.389],[.082,.118,.016],'cap')
    box('desk_beam',[X,Y,H-T-.048],[W-.34,.09,.075],'cap',True)
    box('desk_control',[X+W/2-.19,Y-D/2+.022,H-T-.016],[.177,.051,.031],'ink')
    for j in range(6):
        box(f'button_{j}',[X+W/2-.229+j*.019,Y-D/2-.004,H-T-.016],[.007,.001,.004],'edge')
    cable('arm_harness',[[.065,.04,1.14],[.1,.08,.88],[.23,.04,.79],[.27,-.045,.708],[.23,-.06,.5]],.006,'ink')

def room():
    rm=C['room'];H=rm['height'];Y=rm['back_y'];L=rm['left_x'];R=rm['right_x']
    box('rear_wall',[(L+R)/2,Y,H/2],[R-L,.08,H],'plaster',True)
    for x in [L,R]:
        box(f'wall{x}',[x,Y/2-2,H/2],[.08,Y+4,H],'plaster',True)
        box(f'skirt{x}',[x-np.sign(x)*.04,Y/2-2,.047],[.016,Y+4,.094],'cap')
    box('skirting',[(L+R)/2,Y-.04,.045],[R-L,.018,.09],'cap')
    box('ceiling',[(L+R)/2,Y/2-2,H+.02],[R-L,Y+4,.04],'ceiling')
    for j,x in enumerate(np.arange(L+.35,R,1.1)):
        box('beam'+str(j),[x,.2,H-.04],[.061,8.45,.075],'cap')
        for k,y in enumerate([-2.,-.15,1.3]):
            box(f'light_housing_{j}_{k}',[x+.46,y,H-.048],[.82,.22,.058],'cap')
            box(f'panel_{j}_{k}',[x+.46,y,H-.079],[.765,.162,.014],'led')
    # Fluted timber finish flush with the back wall. No freestanding partitions or furniture.
    bw=rm['panel_width'];bx=rm['panel_center_x']
    box('oak_inlay',[bx,Y-.045,H/2],[bw,.010,H],'birch')
    for j,xx in enumerate(np.arange(-bw/2+.014,bw/2,.026)):
        box(f'reed_{j}',[bx+xx,Y-.0515,H/2],[.0017,.002,H],'oakshadow')
def setup():
    for l in list(world.findall('light')):world.remove(l)
    vis=root.find('visual')
    vis.find('headlight').attrib.update(ambient='.54 .55 .585',diffuse='.13 .13 .14',specular='.13 .13 .13')
    vis.find('global').attrib.update(azimuth='115',elevation='-19',offwidth='1920',offheight='1920',fovy='42')
    vis.find('rgba').set('haze','.80 .82 .85 1')
    node(vis,'quality',offsamples=4,shadowsize=4096)
    node(vis,'map',znear=.002,zfar=12,fogstart=3.8,fogend=7,shadowclip=1.44,shadowscale=1.03)
    node(root,'statistic',center=[0,-.28,.84],extent=2.05)
    for name,pos,direction,diff,sp,shadow in [
        ('panel_left',[-.46,-.75,2.82],[.18,.19,-1],(.21,.21,.22),.19,'true'),
        ('window',[1.95,-.65,2.7],[-.62,.15,-1],(.139,.14,.147),.11,'false'),
        ('bounce',[.6,1.6,2.8],[-.2,-.6,-1],(.087,.084,.081),.14,'false')]:
        node(world,'light',name=name,pos=pos,dir=direction,diffuse=diff,specular=[sp]*3,
             castshadow=shadow,type='spot' if shadow=='true' else 'directional',cutoff=72,exponent=.35)
    phone=C['phone'];node(world,'camera',name='phone',pos=phone['center'],xyaxes=phone['xyaxes'],fovy=phone['fovy'])
    cam('lab_wide',[1.85,-3.08,1.70],[0,-.22,.665],39.5)
    cam('lab_front',[.045,-2.86,1.39],[0,-.317,.717],37.5)
    cam('bench',[.61,-1.54,1.52],[.011,-.405,.965],39)
    cam('nails',[.279,-.842,1.056],[.218,-.567,.905],23)
    cam('replay',[.817,-1.69,1.434],[0,-.31,1.088],37)
    cam('manipulation',[.455,-1.03,1.53],[0,-.335,1.204],30)
    cam('operator',[.02,-.03,1.458],[0,-.516,.967],72)
# Box-local +X, -X, +Y, -Y, +Z, -Z. Same order as s0_zed1218/camera.py
# and s0_mix1218/mixdata.py. RGB values are stored before sensor effects.
TRAIN_RGB = np.array([
    [1., .15, .15], [.15, .80, .15],
    [.15, .30, 1.], [1., .90, .10],
    [1., .25, .85], [.10, .90, .95],
])

def add_d435():
    # Optical axes right/down/forward. MuJoCo camera axes right/up/back.
    for sensor,info in C['d435'].items():
        R=np.asarray(info['R'])
        fov=np.degrees(2*np.arctan(.5*info['height']/info['k'][4]))
        node(world,'camera',name='d435_'+sensor,pos=info['pos'],
             xyaxes=np.r_[R[:,0],-R[:,1]],fovy=fov,
             resolution=[info['width'],info['height']])

def cube_material():
    # One cubemap on the physical box. No plates, duplicate surfaces or depth offsets.
    pixels = np.rint(255 * TRAIN_RGB).astype(np.uint8)
    atlas = np.repeat(np.repeat(pixels[:, None, :], 64, axis=0), 64, axis=1)
    Image.fromarray(atlas).save(ROOT/'surfaces/cube1_six.png')
    node(asset, 'texture', type='cube', name='tex_cube1_six',
         file='surfaces/cube1_six.png', gridsize=[6, 1], gridlayout='RLUDFB')
    material('cube1_six', [1., 1., 1.], s=0., sh=0., texture='tex_cube1_six')

def legacy_block_tags(ob):
    tags=np.load(ROOT/'tags.npy',allow_pickle=False)
    assert tags.shape==(4,8,8)
    for idx,(dim,sg) in enumerate([(0,1),(1,-1),(1,1),(0,-1)]):
        normal=np.eye(3)[dim]*sg
        up=np.array([0,0,1]);right=np.cross(up,normal)
        def square(suffix,dx,dy,width,height,offset,ma):
            center0=normal*(.025+offset)+right*dx+up*(-.028+dy)
            dims=np.abs(right)*width+np.abs(normal)*.000045+up*height
            box(f'blocktag{idx}_{suffix}',center0,dims,ma,parent=ob)
        square('white',0,0,.036,.036,.000036,'paper')
        cell=.030/8
        for j,row in enumerate(tags[idx]):
            changes=np.diff(np.r_[0,(row<128).astype(int),0])
            for first,end in zip(np.where(changes==1)[0],np.where(changes==-1)[0]):
                square(f'{j}_{first}',((first+end)/2-4)*cell,(3.5-j)*cell,(end-first)*cell,cell,.00010,'ink')

def cube(apriltag=False):
    p=C['block'];theta=math.radians(p['yaw_deg'])
    q=np.roll(Rot.from_euler('ZY',[theta,-np.pi/2]).as_quat(),1)
    center=[*p['center_xy'],C['desk']['height']+.02503]
    ob=node(world,'body',name='cube1',pos=center,quat=q)
    node(ob,'freejoint',name='cube1_free')
    node(ob,'inertial',pos=[0,0,0],mass=.06973,diaginertia=[7.2635416667e-5,7.2635416667e-5,2.9054166667e-5])
    node(ob,'geom',type='box',name='cube1_collision',size=[.025,.025,.05],friction=[.6,.005,.0001],
         condim=3,solref=[.015,1],solimp=[.85,.85,.001,.5,2],contype=65535,conaffinity=65535,material='cube_grey' if apriltag else 'cube1_six',group=1)
    if apriltag:
        legacy_block_tags(ob)
    else:
        cube_material()
        add_d435()
    for key in root.find('keyframe').findall('key'):
        key.set('qpos',key.get('qpos')+' '+fmt([*center,*q]))
        if 'qvel' in key.attrib:key.set('qvel',key.get('qvel')+' 0 0 0 0 0 0')
    kh=root.find('keyframe/key[@name="home"]')
    ready=np.fromstring(kh.get('qpos'),sep=' ')
    ctrl=np.fromstring(kh.get('ctrl'),sep=' ')
    for i in [0,1]:
        ready[27*i+6]=(-1 if i==0 else 1)*.066
        ready[27*i+7:27*i+27]=[.03,.08,.055,.13,.18,-.015,.29,.14,.205,.01,.315,.16,.225,.018,.315,.15,.24,.023,.32,.16]
    robot_model=mj.MjModel.from_xml_path(str(ROOT/'lab_robot.xml'))
    ctrl[:]=ready[robot_model.jnt_qposadr[robot_model.actuator_trnid[:,0]]]
    node(root.find('keyframe'),'key',name='lab_ready',qpos=ready,ctrl=ctrl)
def write(path):
    ET.indent(root)
    path.write_text(ET.tostring(root,encoding='unicode')+'\n')
    model=mj.MjSpec.from_file(str(path)).compile()
    print(path.name,model.nq,model.nu,model.ngeom,model.ncam)
    return model
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',type=Path,default=TEL/NAME)
    parser.add_argument('--tags',type=Path,default=TAGS)
    parser.add_argument('--also-apriltag',action='store_true',
                        help='Additionally rebuild the legacy lab_apriltag.xml for old comparisons')
    args=parser.parse_args()
    src=ROOT/'original'/NAME
    if not src.exists():
        src.parent.mkdir(exist_ok=True)
        shutil.copy2(args.source,src)
        shutil.copytree(args.source.parent/'assets',ROOT/'assets',dirs_exist_ok=True)
    if args.also_apriltag and not (ROOT/'tags.npy').exists():
        shutil.copy2(args.tags,ROOT/'tags.npy')
    (ROOT/'surfaces').mkdir(exist_ok=True)
    import os
    os.chdir(ROOT)
    root=ET.parse(src).getroot()
    root.set('model','Marvin_Wuji_S0_lab')
    asset=root.find('asset');world=root.find('worldbody')
    from nails import install
    palette();robot();workstation();room();setup()
    install(asset,world,ROOT)
    ref=write(ROOT/'lab_robot.xml')
    if args.also_apriltag:
        from copy import deepcopy
        saved=root,world,asset
        root=deepcopy(root)
        world=root.find('worldbody')
        asset=root.find('asset')
        cube(apriltag=True)
        write(ROOT/'lab_apriltag.xml')
        root,world,asset=saved
    cube()
    lab=write(ROOT/'lab.xml')
    assert (ref.nq,lab.nq,lab.nu)==(54,61,54)
    print('input',sha(src),'lab',sha(ROOT/'lab.xml'))
