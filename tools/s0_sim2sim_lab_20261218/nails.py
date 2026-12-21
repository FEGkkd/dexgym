"""Visual-only glove details. All geometry coordinates below are in millimetres, in the distal link frame."""
import numpy as np
from PIL import Image
from xml.etree.ElementTree import SubElement
def f(v):return ' '.join('%.10g'%x for x in np.ravel(v))
def write_mesh(asset,folder,name,points,faces):
    path=folder/(name+'.obj')
    with path.open('w') as out:
        for p in points:out.write('v '+f(.001*np.array(p))+'\n')
        if name.startswith('nail'):
            coords=np.array(points)[:,[0,2]]
            for uv in .5+.485*coords/np.max(np.abs(coords),axis=0):
                out.write('vt '+f(uv)+'\n')
        for tri in faces:
            out.write('f '+' '.join((str(i+1)+'/'+str(i+1) if name.startswith('nail') else str(i+1))for i in tri)+'\n')
    SubElement(asset,'mesh',name=name,file='glove/'+path.name,inertia='shell',smoothnormal='true')
def dome(asset,folder,name,width,length):
    # Rounded outline with a shallow transverse camber. Outside normals point toward +Y.
    n=52;verts=[];faces=[]
    for j in range(1,10):
        t=j/9
        for a in np.arange(n)*2*np.pi/n:
            xx,zz=np.sign([np.cos(a),np.sin(a)])*np.abs([np.cos(a),np.sin(a)])**.724*t
            x=width*xx*(1+.033*zz)
            y=-1.04*xx**2-.22*zz**2
            verts.append([x,y,zz*length])
    for j in range(8):
        for i in range(n):
            u=j*n+i;v=j*n+(i+1)%n
            faces.extend([(u,v,u+n),(v,v+n,u+n)])
    center=len(verts);verts.append([0,0,0])
    for k in range(n):faces.append((center,(k+1)%n,k))
    for x,y,z in verts[8*n:9*n]:verts.append([x,-2.25,z])
    last=len(verts);verts.append([0,-2.25,0])
    for i in range(n):
        u=8*n+i;v=8*n+(i+1)%n
        a=center+1+i;b=center+1+(i+1)%n
        faces.extend([(u,v,a),(v,b,a),(last,a,b)])
    write_mesh(asset,folder,name,verts,faces)
def ridge(asset,folder):
    # Ribbing lies around the distal joint, clear of the fingertip sensor.
    p=[];faces=[];n,m=32,8
    for i in range(n):
        a=i*2*np.pi/n
        for j in range(m):
            b=j*2*np.pi/m
            p.append([(7.94+.36*np.cos(b))*np.cos(a),(7.59+.36*np.cos(b))*np.sin(a),.36*np.sin(b)])
            u=m*i+j;v=m*((i+1)%n)+j;s=m*i+(j+1)%m;t=m*((i+1)%n)+(j+1)%m
            faces.extend([(u,v,s),(v,t,s)])
    write_mesh(asset,folder,'knit_ring',p,faces)
def install(asset,world,root):
    folder=root/'assets/glove';folder.mkdir(exist_ok=True)
    dome(asset,folder,'nail_regular',5.04,5.86)
    dome(asset,folder,'nail_thumb',5.65,6.52)
    ridge(asset,folder)
    # Subtle longitudinal brushed finish. Lighting still comes from the MJCF lights.
    rng=np.random.default_rng(1515)
    x=np.linspace(-1,1,256)[None,:]
    reflectance=(.685+.255*np.exp(-((x+.46)/.18)**2)-.17*np.exp(-((x-.13)/.22)**2)+.10*np.sin(7*x+.36))
    texture=reflectance+rng.normal(0,.022,(1,256))+rng.normal(0,.013,(256,256))
    Image.fromarray(np.clip(texture[...,None]*[244,247,255],0,255).astype('uint8')).save(root/'surfaces'/'brushed.png')
    SubElement(asset,'texture',name='nickel',type='2d',file='surfaces/brushed.png')
    for key,rgba,spec,sh in [('brushed','.923 .94 .963 1','.96','.39'),('bezel','.22 .223 .246 1','.46','.37'),
                             ('machine','.74 .755 .799 1','.85','.72'),('weave','.105 .106 .133 1','.035','.18')]:
        SubElement(asset,'material',name=key,rgba=rgba,specular=spec,shininess=sh,**({'texture':'nickel'} if key=='brushed' else {}))
    for side,sg in [('l',1),('r',-1)]:
        for k in ['thumb','index_finger','middle_finger','ring_finger','pinky']:
            stem=side+'_'+k
            parent=world.find(".//body[@name='"+stem+"_distal']")
            assert parent is not None
            thumb=k=='thumb'
            z,y=(-22.55,9.14) if thumb else ((-18.94,8.63) if k=='pinky' else (-19.21,8.19))
            def add(part,kind,pos,mat,**kw):
                SubElement(parent,'geom',name=stem+'_'+part,type=kind,pos=f(.001*np.array(pos)),material=mat,
                           group='1',contype='0',conaffinity='0',mass='0',**kw)
            add('metal_nail','mesh',[0,sg*y,z],'brushed',mesh='nail_thumb' if thumb else 'nail_regular',
                quat='1 0 0 0' if sg==1 else '0 0 0 1')
            for name,r,off,h,mat in [('seat',1.65,.03,.15,'bezel'),('screw',1.34,.19,.095,'machine'),
                                      ('socket',.54,.30,.035,'cap')]:
                add('nail_'+name,'cylinder',[0,sg*(y+off),z+.87],mat,size=f([r*.001,h*.001]),zaxis=f([0,sg,0]))
            for j in range(4):
                add('seam'+str(j),'mesh',[0,sg*.07,-1.32-j*1.11],'weave',mesh='knit_ring')
