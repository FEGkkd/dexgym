"""Wuji Hand2 visual triangles and directional A13 tags, unlit background in camera space.
Same GPU pipeline for physical states, imagined states and independent evaluation.
"""
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch
import warp as wp
import mujoco
from mesh_fk import HandMeshes
from tagged_view import _R, _T, _MID, _STEP, _box, N, texture
_LAST = wp.constant(N - 1)   # last pixel index; was a literal 223 (only valid for N = 224)

@wp.kernel(enable_backward=False)
def _project(verts:wp.array(dtype=wp.vec3), owners:wp.array(dtype=int),
             pos:wp.array2d(dtype=wp.vec3), rot:wp.array2d(dtype=wp.mat33),
             centers:wp.array(dtype=wp.vec3), screen:wp.array2d(dtype=wp.vec3),
             cameras:wp.array2d(dtype=wp.vec3)):
    b,v=wp.tid()
    j=owners[v]
    c=_R*centers[b]+_T
    xyz=_R*(rot[b,j]*verts[v]+pos[b,j])+_T
    cameras[b,v]=xyz
    z=wp.max(xyz[2],0.01)
    screen[b,v]=wp.vec3((xyz[0]*c[2]/z-c[0])/_STEP+_MID,(xyz[1]*c[2]/z-c[1])/_STEP+_MID,1.0/z)

@wp.kernel(enable_backward=False)
def _triangles(sc:wp.array2d(dtype=wp.vec3), camera:wp.array2d(dtype=wp.vec3),
               faces:wp.array2d(dtype=int), mats:wp.array(dtype=int), zimg:wp.array3d(dtype=int)):
    b,i=wp.tid()
    i0=faces[i,0]
    i1=faces[i,1]
    i2=faces[i,2]
    p=sc[b,i0]
    q=sc[b,i1]
    r=sc[b,i2]
    xmin=wp.max(0,int(wp.ceil(wp.min(p[0],wp.min(q[0],r[0])))))
    xmax=wp.min(_LAST,int(wp.floor(wp.max(p[0],wp.max(q[0],r[0])))))
    ymin=wp.max(0,int(wp.ceil(wp.min(p[1],wp.min(q[1],r[1])))))
    ymax=wp.min(_LAST,int(wp.floor(wp.max(p[1],wp.max(q[1],r[1])))))
    if xmin>xmax or ymin>ymax:
        return
    u=q-p
    v=r-p
    area=u[0]*v[1]-u[1]*v[0]
    if wp.abs(area)<1.0e-6:
        return
    a=camera[b,i0]
    d=camera[b,i1]
    e=camera[b,i2]
    if wp.min(a[2],wp.min(d[2],e[2]))<0.015:
        return
    n=wp.normalize(wp.cross(d-a,e-a))
    view=wp.normalize(-a)
    if wp.dot(view,n)<0.0:
        n=-n
    key=wp.vec3(-0.408,-0.816,-0.408)
    diff=wp.max(0.0,wp.dot(key,n))
    fill=wp.max(0.0,wp.dot(wp.vec3(0.87,-0.13,-0.47),n))
    highlight=wp.pow(wp.max(0.0,wp.dot(n,wp.normalize(view+key))),32.0)
    rim=wp.pow(1.0-wp.clamp(wp.dot(n,view),0.0,1.0),3.0)
    shade=16.0+23.0*diff+12.0*fill+32.0*highlight+20.0*rim
    if mats[i]==1:
        shade=61.0+97.0*diff+49.0*fill+76.0*highlight+34.0*rim
    elif mats[i]==2:
        shade=13.0+18.0*diff+8.0*fill+10.0*highlight+9.0*rim
    color=int(wp.clamp(shade,0.0,245.0))
    for y in range(ymin,ymax+1):
        for x in range(xmin,xmax+1):
            dx=float(x)-p[0]
            dy=float(y)-p[1]
            s=(dx*v[1]-dy*v[0])/area
            t=(dy*u[0]-dx*u[1])/area
            if s>=-0.00001 and t>=-0.00001 and s+t<=1.00001:
                depth=1.0/(p[2]+s*u[2]+t*v[2])
                if depth>0.0 and depth<2.0:
                    packed=int(depth*1000000.0)*256+color
                    wp.atomic_min(zimg,b,y,x,packed)

@wp.kernel(enable_backward=False)
def _resolve(depth:wp.array3d(dtype=int), obj:wp.array2d(dtype=float),
             centers:wp.array(dtype=wp.vec3), tex:wp.array3d(dtype=float),
             rgb:wp.array4d(dtype=float)):
    i,y,x=wp.tid()
    c=_R*centers[i]+_T
    dc=wp.normalize(c+wp.vec3((float(x)-_MID)*_STEP,(float(y)-_MID)*_STEP,0.0))
    d=wp.transpose(_R)*dc
    o=wp.transpose(_R)*(-_T)
    b=wp.vec3(obj[i,0],obj[i,1],obj[i,2])
    q=wp.normalize(wp.quat(obj[i,3],obj[i,4],obj[i,5],obj[i,6]))
    t=_box(wp.quat_rotate_inv(q,o-b),wp.quat_rotate_inv(q,d),wp.vec3(0.025,0.025,0.05))
    code=depth[i,y,x]
    fill=159.0+float(y)*0.15
    col=wp.vec3(fill,fill-2.0,fill-3.0)
    if t*dc[2]<float(code//256)*1.0e-6:
        rel=wp.quat_rotate_inv(q,o+t*d-b)
        f=wp.vec3(wp.abs(rel[0])*40.0,wp.abs(rel[1])*40.0,wp.abs(rel[2])*20.0)
        v=float(55.0)
        face=int(-1)
        hor=float(0.0)
        nrm=wp.vec3(0.0,0.0,wp.sign(rel[2]))
        if f[0]>=f[1] and f[0]>=f[2]:
            nrm=wp.vec3(wp.sign(rel[0]),0.0,0.0)
            if rel[0]>0.0:
                face=0
                hor=rel[1]
            else:
                face=3
                hor=-rel[1]
        elif f[1]>=f[2]:
            nrm=wp.vec3(0.0,wp.sign(rel[1]),0.0)
            if rel[1]>0.0:
                face=2
                hor=-rel[0]
            else:
                face=1
                hor=rel[0]
        down=-rel[2]-0.028
        if face>=0 and wp.max(wp.abs(hor),wp.abs(down))<=0.018:
            v=206.0
            if wp.max(wp.abs(hor),wp.abs(down))<0.015:
                u0=wp.clamp(int((hor+0.015)*266.6666667),0,7)
                v0=wp.clamp(int((down+0.015)*266.6666667),0,7)
                v=15.0+191.0*tex[face,v0,u0]
        ncam=_R*wp.quat_rotate(q,nrm)
        v=v*(0.53+0.47*wp.max(0.0,wp.dot(ncam,wp.vec3(0.15,-0.82,-0.55))))
        col=wp.vec3(v*0.94,v,v*1.02)
    elif code<1000000000:
        g=float(code%256)
        col=wp.vec3(g*0.96,g,g*1.035)
    for channel in range(3):
        rgb[i,channel,y,x]=col[channel]

@lru_cache(maxsize=2)
def meshes(device):
    model=mujoco.MjModel.from_binary_path(str(Path(__file__).resolve().parents[1]/"data/scene.mjb"))
    return HandMeshes(model,device)

@torch.no_grad()
def render(state,center):
    device=center.device
    m=meshes(device)
    p,r=m.frames(state.finger_q.detach(),state.wrist_pose.detach())
    n=len(p)
    cam=p.new_empty((n,len(m.verts),3))
    sc=torch.empty_like(cam)
    depths=torch.full((n,N,N),2147483647,dtype=torch.int32,device=device)
    out=p.new_empty((n,3,N,N))
    center=center.contiguous()
    obj=state.object_pose.detach().contiguous()
    stream=wp.stream_from_torch(torch.cuda.current_stream(device))
    def a(x,dtype=None):
        return wp.from_torch(x,dtype=dtype,requires_grad=False)
    wp.launch(_project,dim=(n,len(m.verts)),inputs=[a(m.verts,wp.vec3),a(m.owner),a(p,wp.vec3),a(r,wp.mat33),
              a(center,wp.vec3),a(sc,wp.vec3),a(cam,wp.vec3)],stream=stream,record_tape=False)
    wp.launch(_triangles,dim=(n,len(m.faces)),inputs=[a(sc,wp.vec3),a(cam,wp.vec3),a(m.faces),a(m.mat),a(depths)],
              stream=stream,record_tape=False)
    wp.launch(_resolve,dim=(n,N,N),inputs=[a(depths),a(obj),a(center,wp.vec3),a(texture(device)),a(out)],stream=stream,record_tape=False)
    return out
