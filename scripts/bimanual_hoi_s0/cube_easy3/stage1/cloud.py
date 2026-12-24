"""Complete S0 simulation surfaces, in world metres. No visibility mask or marker IDs."""
import numpy as np
from scipy.spatial.transform import Rotation
from dexgym.tasks.direct.bimanual_hoi_s0.mdp import next_goal_index


def _mesh(m, i):
    k = m.geom_dataid[i]
    assert k >= 0
    v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k]+m.mesh_vertnum[k]]
    f = m.mesh_face[m.mesh_faceadr[k]:m.mesh_faceadr[k]+m.mesh_facenum[k]]
    t = v[f].astype(float)
    area = np.linalg.norm(np.cross(t[:,1]-t[:,0], t[:,2]-t[:,0]), axis=1)*.5
    return t, area.cumsum()


def _sample(t, cdf, n, rng):
    # Oversample by triangle area and spread the retained points over each link.
    k = n*24
    a,b,c = t[np.searchsorted(cdf, rng.random(k)*cdf[-1])].transpose(1,0,2)
    u,v = rng.random((2,k,1))
    pts = a + np.sqrt(u)*((1-v)*(b-a)+v*(c-a))
    d = np.full(k,np.inf)
    out = np.empty((n,3))
    for j in range(n):
        out[j] = pts[d.argmax()]
        delta = pts-out[j]
        np.minimum(d, np.einsum('ij,ij->i',delta,delta),out=d)
    return out


def _box(m):
    # The solid cuboid coincides with the outer six planes of the visual mesh.
    g = m.geom('cube1_collision')
    half = g.size.copy()
    weights = 128/half / np.sum(1/half)
    counts = np.floor(weights).astype(int)
    counts[np.argsort(counts-weights)[:128-counts.sum()]] += 1
    colors = np.array([[1,.15,.15],[.15,.8,.15],[.15,.3,1],[1,.9,.1],[1,.25,.85],[.1,.9,.95]])
    xyz, rgb = [], []
    for axis, n in enumerate(counts):
        # Equal-area distribution on opposite faces. Each pair is centred.
        uv = np.column_stack(((np.arange(n)+.5)/n, (np.arange(n)*.61803398875+.5)%1))
        q = np.insert(uv*2-1, axis, 1., axis=1)*half
        xyz.extend([q,-q])
        rgb.extend([np.tile(colors[axis*2+k],(n,1)) for k in (0,1)])
    rot = Rotation.from_quat(g.quat[[1,2,3,0]]).as_matrix()
    return np.vstack(xyz) @ rot.T + g.pos, np.vstack(rgb)


class Cloud:
    counts = (384,384,256,256)

    def __init__(self,e):
        m = e.batch.physics.model
        rng = np.random.default_rng(1217)
        geom, local = [], []
        for prefix in ('l_visual_','r_visual_'):
            ids = [i for i in range(m.ngeom) if m.geom(i).name.startswith(prefix)]
            assert len(ids)==27
            meshes = [_mesh(m,i) for i in ids]
            area = np.array([cdf[-1] for _,cdf in meshes])
            target = 7 + (384-7*len(ids))*area/area.sum()
            counts = np.floor(target).astype(int)
            counts[np.argsort(counts-target)[:384-counts.sum()]] += 1
            for i,(t,cdf),n in zip(ids,meshes,counts):
                local.append(_sample(t,cdf,n,rng))
                geom.extend([i]*n)
        self.geom = np.array(geom)
        self.local = np.vstack(local)
        self.template = np.zeros((1280,7), np.float32)
        self.template[:,6] = np.repeat(np.arange(4),self.counts)
        self.template[:768,3:6] = (.65,.65,.65)
        self.box, rgb = _box(m)
        self.template[768:,3:6] = np.tile(rgb,(2,1))

    def batch(self,e):
        data = e.batch.physics.data
        out = np.repeat(self.template[None],len(data),axis=0)
        for row,d in zip(out,data):
            rot = d.geom_xmat[self.geom].reshape(-1,3,3)
            row[:768,:3] = np.einsum('nij,nj->ni',rot,self.local)+d.geom_xpos[self.geom]
        goal = e._goal(next_goal_index(e.progress,e.limit(e.progress.cursor)))
        for start,pose in ((768,e._state.object_pose),(1024,goal.object_pose)):
            p = pose.detach().cpu().numpy()
            R = Rotation.from_quat(p[:,3:]).as_matrix()
            out[:,start:start+256,:3] = self.box @ R.transpose(0,2,1) + p[:,None,:3]
        return out

    def __call__(self,e):
        result = self.batch(e)
        return result[0] if len(result)==1 else result
