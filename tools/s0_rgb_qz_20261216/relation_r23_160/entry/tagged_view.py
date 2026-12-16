"""Nearest visible surface of an oriented box and the two landmark hands."""
import torch
import warp as wp
"""A13 virtual main RGB view"""
import numpy as np

N = 160   # R23@160 (relation_dino_v1 used 224); the window stays SPAN = 0.20 m
SPAN = 0.20
LIMIT = 0.10
WH = (1920, 1080)
# Virtual camera with the human main-view geometry, not live station calibration.
K0 = np.array([[1357.8243408203125, 0.0, 975.671875], [0.0, 1357.02734375, 545.7060546875], [0.0, 0.0, 1.0]])
T0 = np.array([[1.0, -0.0, -0.0, 0.0455005355], [0.0, -0.0, -1.0, -0.0], [-0.0, 1.0, -0.0, 0.4366412163], [0.0, 0.0, 0.0, 1.0]])
wp.init()

_R = wp.constant(wp.mat33(*T0[:3, :3].ravel().tolist()))
_T = wp.constant(wp.vec3(*T0[:3, 3].tolist()))
_FX = wp.constant(float(K0[0, 0]))
_FY = wp.constant(float(K0[1, 1]))
_CX = wp.constant(float(K0[0, 2]))
_CY = wp.constant(float(K0[1, 2]))
_STEP = wp.constant(SPAN / N)
_MID = wp.constant((N - 1) / 2)
_W = wp.constant(WH[0])
_H = wp.constant(WH[1])


@wp.func
def _box(o: wp.vec3, d: wp.vec3, half: wp.vec3):
    # Slab intersection in object coordinates. Explicitly handle parallel rays.
    near = float(0.0)
    far = float(1.0e6)
    for i in range(3):
        if wp.abs(d[i]) < 1.0e-8:
            if wp.abs(o[i]) > half[i]:
                far = -1.0
        else:
            inv = 1.0 / d[i]
            p = -o[i] * inv
            r = half[i] * wp.abs(inv)
            near = wp.max(near, p - r)
            far = wp.min(far, p + r)
    if near > far:
        return 1.0e6
    return near


@wp.func
def _sphere(a: wp.vec3, d: wp.vec3, r2: float, prev: float):
    # d is unit length. Work with the perpendicular residual to avoid subtracting
    # two large squared ranges for millimetre-sized fingertips.
    s = wp.dot(a, d)
    dr = a - s * d
    h2 = r2 - wp.dot(dr, dr)
    if h2 >= 0.0:
        t = s - wp.sqrt(h2)
        if t > 0.0:
            return wp.min(prev, t)
    return prev


@wp.func
def _capsule(a: wp.vec3, b: wp.vec3, d: wp.vec3, r: float, prev: float):
    ab = b - a
    r2 = r * r
    hit = _sphere(a, d, r2, prev)
    hit = _sphere(b, d, r2, hit)
    ll = wp.dot(ab, ab)
    if ll > 1.0e-12:
        # Resolve the ray in the plane perpendicular to the capsule axis.
        inv = 1.0 / ll
        v = d - (wp.dot(d, ab) * inv) * ab
        u = a - (wp.dot(a, ab) * inv) * ab
        vv = wp.dot(v, v)
        if vv > 1.0e-10:
            s = wp.dot(u, v) / vv
            dr = u - s * v
            h2 = r2 - wp.dot(dr, dr)
            if h2 >= 0.0:
                t = s - wp.sqrt(h2 / vv)
                along = wp.dot(t * d - a, ab)
                if t > 0.0 and along >= 0.0 and along <= ll:
                    hit = wp.min(hit, t)
    return hit


@wp.func
def _point(h: wp.array4d(dtype=float), i: int, side: int, j: int):
    return wp.vec3(h[i, side, j, 0], h[i, side, j, 1], h[i, side, j, 2])


@wp.kernel(enable_backward=False)
def _rays(hand: wp.array4d(dtype=float), obj: wp.array2d(dtype=float), center: wp.array2d(dtype=float),
          tex: wp.array3d(dtype=float), out: wp.array4d(dtype=float)):
    i, y, x = wp.tid()
    # Window centred on the given world point (reference object centre), fixed metric span.
    c = _R * wp.vec3(center[i, 0], center[i, 1], center[i, 2]) + _T
    dc = wp.normalize(c + wp.vec3((float(x)-_MID)*_STEP, (float(y)-_MID)*_STEP, 0.0))
    d = wp.transpose(_R) * dc
    o = wp.transpose(_R) * (-_T)
    b = wp.vec3(obj[i, 0], obj[i, 1], obj[i, 2])
    q = wp.normalize(wp.quat(obj[i, 3], obj[i, 4], obj[i, 5], obj[i, 6]))
    t = _box(wp.quat_rotate_inv(q, o - b), wp.quat_rotate_inv(q, d),
             wp.vec3(0.025, 0.025, 0.05))
    box_t = t
    # One wrist + five ordered digits, each with 3 anchors and a fingertip.
    # The first link per digit fills the palm. The last site is on the surface.
    for k in range(40):
        side = k // 20
        j = k % 20
        a_idx = j
        radius = float(0.0083)
        if j < 4:
            radius = 0.009
        if j % 4 == 0:
            a_idx = 0
            radius = 0.013
        a = _point(hand, i, side, a_idx) - o
        p = _point(hand, i, side, j + 1) - o
        if j % 4 == 3:
            p = p - radius * wp.normalize(p - a)
        t = _capsule(a, p, d, radius, t)

    value = 155.0 + float(y)*0.2
    col = wp.vec3(value, value-6.0, value-9.0)
    if t < 1.5:
        value = 36.0 + wp.clamp((c[2]-t*dc[2])*195.0,-15.0,30.0)
        col = wp.vec3(value,value+1.0,value+3.0)
        if t == box_t:
            rel = wp.quat_rotate_inv(q, o+t*d-b)
            f = wp.vec3(wp.abs(rel[0])*40.0,wp.abs(rel[1])*40.0,wp.abs(rel[2])*20.0)
            v = float(55.0)
            face = int(-1)
            hor = float(0.)
            if f[0] >= f[1] and f[0] >= f[2]:
                if rel[0] > 0.:
                    face = 0
                    hor = rel[1]
                else:
                    face = 3
                    hor = -rel[1]
            elif f[1] >= f[2]:
                if rel[1] > 0.:
                    face = 2
                    hor = -rel[0]
                else:
                    face = 1
                    hor = rel[0]
            down = -rel[2] - 0.028
            if face >= 0 and wp.max(wp.abs(hor),wp.abs(down)) <= 0.018:
                v = 206.0
                if wp.max(wp.abs(hor),wp.abs(down)) < 0.015:
                    u0 = wp.clamp(int((hor+0.015)*266.6666667),0,7)
                    v0 = wp.clamp(int((down+0.015)*266.6666667),0,7)
                    v = 15.0 + 191.0 * tex[face,v0,u0]
            # Diffuse light from above camera, no artificial face color code.
            nrm = wp.vec3(0.,0.,wp.sign(rel[2]))
            if f[0] >= f[1] and f[0] >= f[2]:
                nrm = wp.vec3(wp.sign(rel[0]),0.,0.)
            elif f[1] >= f[2]:
                nrm = wp.vec3(0.,wp.sign(rel[1]),0.)
            ncam = _R * wp.quat_rotate(q,nrm)
            v = v * (0.53 + 0.47 * wp.max(0.,wp.dot(ncam,wp.vec3(0.15,-0.82,-0.55))))
            col = wp.vec3(v*0.94,v,v*1.02)
    for j in range(3):
        out[i,j,y,x]=col[j]

from pathlib import Path
from functools import lru_cache
@lru_cache(maxsize=4)
def texture(device):
    return torch.tensor(np.load(Path(__file__).with_name("tags.npy")),device=device,dtype=torch.float32)/255.

def render(state, center):
    """NxN RGB of a 0.20 m square window at the depth of `center` (world, per env)."""
    h=state.hand_points.detach().float().contiguous()
    obj=state.object_pose.detach().float().contiguous()
    center=center.detach().float().contiguous()
    assert h.shape[1:]==(2,21,3) and obj.shape[1:]==(7,) and center.shape==(len(h),3)
    rgb=h.new_empty((len(h),3,N,N))
    wp.launch(_rays,dim=(len(h),N,N),inputs=[wp.from_torch(t,requires_grad=False) for t in (h,obj,center,texture(h.device),rgb)],
              stream=wp.stream_from_torch(torch.cuda.current_stream(h.device)),block_dim=128,record_tape=False)
    return rgb
