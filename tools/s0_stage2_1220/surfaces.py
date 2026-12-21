"""Lab geometry in the 54 Stage-1 visual-geom frames, plus the object body.

No GL context, no stepping, no robot I/O. LabScene mirrors TrainD435's draw
groups. It places the full MuJoCo meshes for a raster reference, independently
of the surface samples used by the torch point projector.
"""
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation


# Order +X, -X, +Y, -Y, +Z, -Z (cube1 local frame).
IDEAL = np.array([[1, .15, .15], [.15, .8, .15], [.15, .3, 1],
                  [1, .9, .1], [1, .25, .85], [.1, .9, .95]])
LAB = np.array([[255, 38, 38], [38, 204, 38], [38, 76, 255],
                [255, 230, 26], [255, 64, 217], [26, 230, 242]]) / 255.


def _rot(q):
    return Rotation.from_quat(np.asarray(q)[..., [1, 2, 3, 0]]).as_matrix()


class LabScene:
    """Set geom_xpos/xmat for mjv_updateScene. Do not call mj_forward after set().

    world_from_reference maps input W -> full workcell. Use optics.visible()
    (groups 0,1,4,5, no sites). Only rigidly inferable lab components are used.
    """
    def __init__(self, src, lab_path, world_from_reference):
        self.model = m = mj.MjModel.from_xml_path(str(Path(lab_path).resolve()))
        self.data = d = mj.MjData(m)
        mj.mj_forward(m, d)
        T = np.asarray(world_from_reference, dtype=np.float64)
        self.R, self.t = T[:3, :3], T[:3, 3]
        order = [i for side in ('l_', 'r_') for i in range(src.ngeom)
                 if src.geom(i).name.startswith(side + 'visual_')]
        names = [src.body(src.geom_bodyid[i]).name for i in order]
        if len(order) != 54 or len(set(names)) != 54:
            raise ValueError('Expected one visual geom per Stage-1 hand body')
        anchor = {name: i for i, name in enumerate(names)}
        alias = {'l_wrist': 'left_wrist', 'r_wrist': 'right_wrist'}
        rigid = {part + side: w for side, w in [('L', 'l_wrist'), ('R', 'r_wrist')]
                 for part in ('TCP_Link_', 'Link7_')}
        self.cube = m.geom('cube1_collision').id
        self.is_box = np.arange(m.ngeom) == self.cube
        self.is_extra = np.zeros(m.ngeom, dtype=bool)
        self.is_hand = np.zeros(m.ngeom, dtype=bool)
        rows = []
        for g, b in enumerate(m.geom_bodyid):
            body = m.body(b).name
            if g == self.cube or not b:
                continue
            if body not in rigid and not body.startswith(('l_', 'r_')):
                m.geom_group[g] = 3  # Hide upstream arms and accessories as in TrainD435.
                continue
            if m.geom_group[g] not in (0, 1, 4, 5):
                continue
            name = rigid.get(body, body)
            bi = m.body(name).id
            if m.body_weldid[b] != m.body_weldid[bi]:
                raise ValueError(f'{body} is not rigid with {name}')
            # lab geom -> lab body; mounting accessories use the wrist frame.
            inv = d.xmat[bi].reshape(3, 3).T
            bR = inv @ d.geom_xmat[g].reshape(3, 3)
            bp = inv @ (d.geom_xpos[g] - d.xpos[bi])
            # The shard stores source *geom* frames, not body frames. Mesh
            # inertial-axis centering can differ between compiled models.
            j = anchor[alias.get(name, name)]
            src_g = order[j]
            inv_src = _rot(src.geom_quat[src_g]).T
            rows.append((g, j, inv_src @ bR, inv_src @ (bp - src.geom_pos[src_g])))
            self.is_extra[g] = body in rigid
            self.is_hand[g] = True
        self.gids, self.idx, self.local_R, self.local_p = map(np.asarray, zip(*rows))
        if set(self.idx) != set(range(54)) or not self.is_extra.any():
            raise ValueError('Lab geometry does not cover all source anchors and wrists')
        self.cube_R = _rot(m.geom_quat[self.cube])
        self.cube_p = m.geom_pos[self.cube].copy()
        if not np.allclose(m.geom_size[self.cube], src.geom('cube1_collision').size):
            raise ValueError('Different cube half-extents in lab and training model')

    def set(self, geo, obj):
        geo = np.asarray(geo, dtype=float)
        obj = np.asarray(obj, dtype=float)
        if geo.shape != (54, 12) or obj.shape != (7,):
            raise ValueError('Expected one (54,12) geo and (7,) xyzw body pose')
        d = self.data
        rows = geo[self.idx]
        rot = self.R @ rows[:, 3:].reshape(-1, 3, 3)
        d.geom_xmat[self.gids] = (rot @ self.local_R).reshape(-1, 9)
        d.geom_xpos[self.gids] = (rows[:, :3] @ self.R.T + self.t
                                  + np.einsum('nij,nj->ni', rot, self.local_p))
        box_R = self.R @ Rotation.from_quat(obj[3:]).as_matrix()
        d.geom_xmat[self.cube] = (box_R @ self.cube_R).ravel()
        d.geom_xpos[self.cube] = self.R @ obj[:3] + self.t + box_R @ self.cube_p
        return d


def _allocate(weights, n):
    raw = n * np.asarray(weights) / np.sum(weights)
    counts = np.floor(raw).astype(int)
    counts[np.argsort(counts - raw, kind='stable')[:n - counts.sum()]] += 1
    return counts


def _surface(m, g):
    """Return area and sampler for a compiled mesh or axisymmetric accessory."""
    kind = int(m.geom_type[g])
    if kind == int(mj.mjtGeom.mjGEOM_MESH):
        k = m.geom_dataid[g]
        v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k]+m.mesh_vertnum[k]]
        f = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k]+m.mesh_facenum[k]]
        t = v[f].astype(float)
        cross = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        length = np.linalg.norm(cross, axis=1)
        good = length > 1e-16
        t, length = t[good], length[good]
        normal = cross[good] / length[:, None]
        cdf = length.cumsum()

        def sample(n, rng):
            ids = np.searchsorted(cdf, rng.random(n) * cdf[-1])
            a, b, c = t[ids].transpose(1, 0, 2)
            u, w = rng.random((2, n, 1))
            return a + np.sqrt(u) * ((1-w)*(b-a) + w*(c-a)), normal[ids]

        return cdf[-1] * .5, sample

    if kind not in (int(mj.mjtGeom.mjGEOM_CAPSULE), int(mj.mjtGeom.mjGEOM_CYLINDER)):
        raise ValueError(f'Unsupported visible geom {m.geom(g).name} ({kind})')
    r, h = m.geom_size[g, :2]
    capsule = kind == int(mj.mjtGeom.mjGEOM_CAPSULE)
    side = 4 * np.pi * r * h
    area = side + (4 if capsule else 2) * np.pi * r ** 2

    def sample(n, rng):
        angle = rng.random(n) * 2 * np.pi
        normal = np.stack([np.cos(angle), np.sin(angle), np.zeros(n)], 1)
        xyz = normal * r
        z = rng.uniform(-1, 1, n)
        xyz[:, 2] = h * z
        caps = rng.random(n) >= side / area
        if capsule:
            normal[caps, :2] *= np.sqrt(1-z[caps, None]**2)
            normal[caps, 2] = z[caps]
            xyz[caps] = normal[caps] * r
            xyz[caps, 2] += h * np.sign(z[caps])
        else:
            normal[caps, :2] = 0.
            normal[caps, 2] = np.sign(z[caps])
            xyz[caps, :2] *= np.sqrt(np.abs(z[caps, None]))
            xyz[caps, 2] = h * np.sign(z[caps])
        return xyz, normal

    return area, sample


def _spread(xyz, n):
    """Deterministic farthest-point sampling from area-uniform candidates."""
    best = np.full(len(xyz), np.inf)
    ids = np.empty(n, dtype=int)
    for i in range(n):
        j = ids[i] = best.argmax()
        q = xyz - xyz[j]
        np.minimum(best, np.einsum('ij,ij->i', q, q), out=best)
    return ids


def build(src, lab_path, hand_n=8000, box_n=2000, seed=1220):
    """Generate once. Positions and outward normals are in anchor-local axes.

    RGB is unlit material albedo; lighting, RGB registration and noise are
    camera-dependent. The point order has no semantic meaning after projection.
    """
    scene = LabScene(src, lab_path, np.eye(4))
    m = scene.model
    rng = np.random.default_rng(seed)
    area, samplers = zip(*[_surface(m, g) for g in scene.gids])
    rows = []

    def add(idx, xyz, normal, ideal, color, extra):
        n = len(xyz)
        rows.append((np.full(n, idx, np.int64), xyz, normal,
                     np.broadcast_to(ideal, xyz.shape), np.broadcast_to(color, xyz.shape),
                     np.full(n, extra, bool)))

    for i, n in enumerate(_allocate(area, hand_n)):
        if not n:
            continue
        g = scene.gids[i]
        xyz, normal = samplers[i](n*8, rng)
        ids = _spread(xyz, n)
        rot = scene.local_R[i]
        mat = m.geom_matid[g]
        color = m.mat_rgba[mat, :3] if mat >= 0 else m.geom_rgba[g, :3]
        add(scene.idx[i], xyz[ids] @ rot.T + scene.local_p[i], normal[ids] @ rot.T,
            .65, color, scene.is_extra[g])

    half = m.geom_size[scene.cube]
    for face, n in enumerate(_allocate(np.repeat(1./half, 2), box_n)):
        axis = face // 2
        sign = 1 - 2*(face % 2)
        # Equal-area low-discrepancy surface samples on each planar face.
        k = np.arange(n) + .5
        uv = np.column_stack((k/n, (k*.61803398875) % 1))
        xyz = np.insert(uv*2-1, axis, sign, axis=1)*half
        normal = np.zeros_like(xyz)
        normal[:, axis] = sign
        add(54, xyz @ scene.cube_R.T + scene.cube_p, normal @ scene.cube_R.T,
            IDEAL[face], LAB[face], False)

    fields = ('idx', 'xyz', 'normal', 'rgb0', 'rgb', 'extra')
    out = {k: np.concatenate(v) for k, v in zip(fields, zip(*rows))}
    for name in ('xyz', 'normal', 'rgb0', 'rgb'):
        out[name] = np.ascontiguousarray(out[name], dtype=np.float32)
    if len(out['idx']) != hand_n + box_n or not np.allclose(np.linalg.norm(out['normal'], axis=1), 1., atol=1e-5):
        raise ValueError('Invalid surface count or degenerate normal')
    return out
