"""Wrist-frame policy on the robot: observation (1199 columns), network, action decoding, cube input. NumPy only, no ROS.

Every formula mirrors dexgym bimanual_hoi_s0 (mdp.wrist_observation, decode_action, commit_history, perception.project_abd);
check_sim.py runs both side by side. Poses are xyz + xyzw, metres, radians, left hand first.

One control (20 ms): the newest cube picture is paired with the arm joints of the moment it was taken, giving the cube as each
wrist saw it; without a new picture the last one is repeated. The last four such entries go into the observation.
"""
from bisect import bisect_left
from collections import Counter, deque
import json
from math import pi

import numpy as np

SIDES = ('left', 'right')
MS = 1_000_000
EPS = float(np.finfo(np.float32).eps)


# ------------------------------------------------------------------ quaternions xyzw, batched
def _norm(v): return np.sqrt((v*v).sum(-1))
def _unit(q): return q/np.maximum(_norm(q), EPS)[..., None]
def conj(q): return q*np.array([-1, -1, -1, 1], q.dtype)


def cross(a, b):
    return np.stack((a[..., 1]*b[..., 2]-a[..., 2]*b[..., 1], a[..., 2]*b[..., 0]-a[..., 0]*b[..., 2], a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]), -1)


def qmul(a, b):
    av, aw, bv, bw = a[..., :3], a[..., 3:], b[..., :3], b[..., 3:]
    return np.concatenate((aw*bv+bw*av+cross(av, bv), aw*bw-(av*bv).sum(-1, keepdims=True)), -1)


def rotate(q, v):
    u = np.broadcast_to(q[..., :3], np.broadcast_shapes(q[..., :3].shape, v.shape)); v = np.broadcast_to(v, u.shape)
    c = 2*cross(u, v)
    return v+q[..., 3:]*c+cross(u, c)


def exp_so3(r):
    n = _norm(r)[..., None]; half = .5*n
    return np.concatenate((r*np.where(n > 0, np.sin(half)/np.where(n > 0, n, 1), .5), np.cos(half)), -1).astype(r.dtype)


def log_so3(q):
    q = _unit(q); q = np.where(q[..., 3:] < 0, -q, q); n = _norm(q[..., :3])[..., None]
    return q[..., :3]*np.where(n > EPS, 2*np.arctan2(n, q[..., 3:])/np.maximum(n, EPS), 2.).astype(q.dtype)


def between(actual, target): return log_so3(qmul(target, conj(actual)))
def relative(a, b): return np.concatenate((rotate(conj(a[..., 3:]), b[..., :3]-a[..., :3]), _unit(qmul(conj(a[..., 3:]), b[..., 3:]))), -1)


def pose9(p):
    q = p[..., 3:]; x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.concatenate((p[..., :3], np.stack((1-2*(y*y+z*z), 2*(x*y+w*z), 2*(x*z-w*y), 2*(x*y-w*z), 1-2*(x*x+z*z), 2*(y*z+w*x)), -1)), -1)


# ------------------------------------------------------------------ 4x4
def inv(T):
    out = np.zeros(T.shape); R = np.swapaxes(T[..., :3, :3], -1, -2)
    out[..., :3, :3], out[..., :3, 3], out[..., 3, 3] = R, -(R@T[..., :3, 3:])[..., 0], 1.
    return out


def mat(p):
    p = np.asarray(p, float); q = _unit(p[..., 3:]); T = np.zeros(p.shape[:-1]+(4, 4)); c = pose9(np.concatenate((p[..., :3], q), -1))
    T[..., :3, 0], T[..., :3, 1], T[..., :3, 3], T[..., 3, 3] = c[..., 3:6], c[..., 6:9], p[..., :3], 1.
    T[..., :3, 2] = cross(T[..., :3, 0], T[..., :3, 1])
    return T


def quat(R):
    """Rotation matrix to xyzw, w >= 0."""
    m = R; t = np.array([m[0, 0]-m[1, 1]-m[2, 2], m[1, 1]-m[0, 0]-m[2, 2], m[2, 2]-m[0, 0]-m[1, 1], m[0, 0]+m[1, 1]+m[2, 2]]); i = int(np.argmax(t)); q = np.empty(4)
    if i == 3: q[:] = m[2, 1]-m[1, 2], m[0, 2]-m[2, 0], m[1, 0]-m[0, 1], 1+t[3]
    else:
        j, k = (i+1) % 3, (i+2) % 3; q[i], q[j], q[k], q[3] = 1+t[i], m[j, i]+m[i, j], m[k, i]+m[i, k], m[k, j]-m[j, k]
    q /= np.linalg.norm(q)
    return -q if q[3] < 0 else q


def pose7(T): return np.r_[T[:3, 3], quat(T[:3, :3])]
def angle(R): return float(np.arccos(np.clip((np.trace(R)-1)/2, -1, 1)))


def rigid(T, name='transform'):
    T = np.array(T, float)
    if T.shape != (4, 4) or not np.isfinite(T).all() or abs(T[3]-[0, 0, 0, 1]).max() > 1e-8 or abs(T[:3, :3].T@T[:3, :3]-np.eye(3)).max() > 1e-4 or np.linalg.det(T[:3, :3]) <= 0:
        raise ValueError(name+' 不是刚体变换')
    u, _, v = np.linalg.svd(T[:3, :3]); T[:3, :3] = u@v   # calibration files are rounded
    return T


def _array(x, shape, name, dtype=float):
    x = np.asarray(x, dtype)
    if x.shape != shape or not np.isfinite(x).all(): raise ValueError(f'{name} 应为 {shape} 的有限数值')
    return x


class Bundle:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            self.info = json.loads(str(z['info'])); self.d = {k: z[k] for k in z.files if k != 'info'}
        if self.info.get('schema') not in ('pose-policy-1', 'pose-policy-2') or self.info['observation'] != 1199: raise ValueError('不是手腕坐标系策略包')
        if (self.info['schema'] == 'pose-policy-2') != any(k.endswith('p_points') for k in self.d): raise ValueError('策略包的物体点和版本号对不上')   # version 2: the policy also looks at the object's points; older code must refuse it
        self.total, self.states = int(self.info['total']), len(self.d['q_ref'])
        self.label = '%s@%d' % (self.info['run'], self.info['iteration'])


# ------------------------------------------------------------------ policy
class Policy:
    """reset(...) then one step(...) per 20 ms. All inputs in the reference frame of the trajectory."""

    def __init__(self, bundle):
        b, d = bundle, bundle.d; self.b = bundle; f = lambda k: d[k].astype(np.float32); i = b.info
        self.nets, self.mix = [], d['mix'].astype(np.float32) if 'mix' in d else None   # mix (controls, nets): several policies of one trajectory, their actions weighted per control (deploy/mix_bundle.py)
        for n in range(1 if self.mix is None else self.mix.shape[1]):
            g = f'n{n}_' if n else ''; layers = []
            while f'{g}w{len(layers)}' in d: k = len(layers); layers.append((np.asfortranarray(f(f'{g}w{k}')), f(f'{g}b{k}')))
            self.nets.append((layers, f(g+'norm_mean'), f(g+'norm_std'), {k: f(g+'p_'+k) for k in ('points', 'w0', 'b0', 'w1', 'b1', 'w2', 'b2', 'enter', 'middle', 'scale') if g+'p_'+k in d} if g+'p_points' in d else None))
        self.q_ref, self.wrist_ref, self.object_ref = f('q_ref'), f('wrist_ref'), f('object_ref'); self.squeeze = f('finger_squeeze')
        self.lower, self.upper, self.range = f('lower'), f('upper'), d['finger_range']; self.a = i['action']; self.dt = i['control_dt']; self.hold = i['start_hold']
        self.down = (d['gravity']/np.linalg.norm(d['gravity'])).astype(np.float32); self.ahead = np.arange(*i['future']); self.total = b.total; self.n = b.states; self.step_n = None

    def reset(self, wrist, twist, fingers, pending=None):
        """wrist (2,7) and twist (2,6) measured now; pending: the 40 finger angles last sent (the filter continues from them)."""
        self.prior, self.prior_twist = np.asarray(wrist, np.float32).copy(), np.asarray(twist, np.float32).copy()
        self.pending = np.array(fingers if pending is None else pending, np.float32); self.actions = np.zeros((5, 52), np.float32); self.step_n = self.cursor = 0

    def _frames(self):
        wait = max(self.hold-self.step_n, 0)
        return np.minimum(self.cursor+np.maximum(self.ahead-wait, 0), self.n-1)

    def goal_frame(self): return self.cursor if self.step_n < self.hold else min(self.cursor+1, self.n-1)

    def observe(self, q, qd, wrist, twist, seen):
        """q, qd (40), wrist (2,7), twist (2,6) world, seen (4,2,7): the cube in each wrist, newest first."""
        F = self._frames(); W = wrist[None]; hands = []
        fw = pose9(relative(W, self.wrist_ref[F])); fo = pose9(relative(W, self.object_ref[F][:, None])); past = pose9(seen); fq = self.q_ref[F]
        c = conj(wrist[:, 3:]); tw = np.concatenate((rotate(c, twist[:, :3]), rotate(c, twist[:, 3:])), -1); down = rotate(c, np.broadcast_to(self.down, (2, 3))); A = self.actions
        for h in range(2):
            s = slice(20*h, 20*h+20)
            hands += [fw[:, h], fq[:, s], fo[:, h], past[:, h], q[s], qd[s], tw[h], down[h], np.concatenate((A[:, s], A[:, 40+3*h:43+3*h], A[:, 46+3*h:49+3*h]), -1)]
        return np.concatenate([x.reshape(-1) for x in hands]+[pose9(relative(wrist[0], wrist[1]))]).astype(np.float32)

    def act(self, obs):
        if self.mix is None: return self._net(0, obs)
        weight = self.mix[min(self.step_n or 0, len(self.mix)-1)]
        return sum(weight[n]*self._net(n, obs) for n in np.flatnonzero(weight))

    def _net(self, n, obs):
        layers, mean, std, shape = self.nets[n]; x = (obs-mean)/std
        for k, (w, b) in enumerate(layers):
            x = w@x+b
            if k == 0 and shape is not None: x = x+shape['enter']@((self._shape(shape, obs)-shape.get('middle', 0))*shape.get('scale', 1))
            if k+1 < len(layers): x = self._elu(x)
        return np.tanh(x)

    @staticmethod
    def _elu(x): return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))

    def _shape(self, p, obs):
        """The object's points where the observation says the object is, in both wrist frames -> 2 x 32 numbers (supermimic/object_points.py)."""
        out = []
        for h, at in enumerate(self.b.info['object_points']['columns']):
            seen = obs[at:at+9]; x, y = seen[3:6], seen[6:9]; q = (seen[:3]+p['points']@np.stack((x, y, np.cross(x, y))))/np.float32(self.b.info['object_points']['scale_m'])
            v = self._elu((self._elu(q@p['w0'].T+p['b0'])@p['w1'].T).max(0)+p['b1']); out.append(self._elu(p['w2']@np.concatenate((v, np.float32([h == 0, h == 1])))+p['b2']))
        return np.concatenate(out)

    @staticmethod
    def _cap(v, m): return v*np.minimum(m/np.maximum(_norm(v), EPS), 1)[..., None]

    def _limit(self, request, prior, speed, acc):
        prior = self._cap(prior, speed)
        return self._cap(prior+self._cap(request-prior, acc*self.dt), speed)

    @staticmethod
    def _first(cands, velocity, error, prior, residual, speed, step):
        e = EPS*16
        ok = (_norm(error) <= residual+e*(1+residual)) & (_norm(velocity) <= speed+e*(1+speed)) & (_norm(velocity-prior[:, None]) <= step+e*(1+step))
        return cands[np.arange(2), ok.argmax(1)], ok.any(1)

    def bound(self, raw):  # finger_room: the bending joints may go that many times as far (mdp.bound_action)
        m = np.ones(52, np.float32); m[:40][np.arange(40) % 4 != 1] = self.a.get('finger_room', 1.); return np.clip(raw, -m, m).astype(np.float32)

    def decode(self, raw):
        a, g = self.a, self.goal_frame(); prev = self.actions[0]; u = self.bound(raw); al = a['action_ema_alpha']; wa = a.get('wrist_ema_alpha'); wa = al if wa is None else wa
        u = np.concatenate((al*u[:40]+(1-al)*prev[:40], wa*u[40:]+(1-wa)*prev[40:])).astype(np.float32)
        t, r = self._cap(u[40:46].reshape(2, 3), 1.), self._cap(u[46:].reshape(2, 3), 1.); u = np.concatenate((u[:40], t.ravel(), r.ravel())).astype(np.float32)
        q = self.q_ref[g]+self.squeeze[g]+a['finger_rad']*u[:40]; ref = self.wrist_ref[g]; P, Q = ref[:, :3], ref[:, 3:]
        want = np.concatenate((P+rotate(Q, a['translation_m']*t), _unit(qmul(Q, exp_so3(a['rotation_rad']*r)))), -1).astype(np.float32); dt = self.dt; p0, q0 = self.prior[:, :3], self.prior[:, 3:]; v0, w0 = self.prior_twist[:, :3], self.prior_twist[:, 3:]
        vel = lambda x: np.concatenate(((x[:, :3]-p0)/dt, between(q0, x[:, 3:])/dt), -1); V = vel(want); S, D, ALPHA, OMEGA = a['linear_speed'], a['linear_acceleration'], a['angular_acceleration'], a['angular_speed']
        lin, ang = self._limit(V[:, :3], v0, S, D), self._limit(V[:, 3:], w0, OMEGA, ALPHA)
        p1 = p0+dt*lin; r1 = _unit(qmul(exp_so3(dt*ang), q0)); B = vel(ref)
        ps = np.stack((p1, P+self._cap(p1-P, a['translation_m']), P, p0, p0+dt*self._limit(B[:, :3], v0, .999*S, .998*D)), 1)
        rs = np.stack((r1, _unit(qmul(exp_so3(self._cap(between(Q, r1), a['rotation_rad'])), Q)), Q, q0, _unit(qmul(exp_so3(dt*self._limit(B[:, 3:], w0, .999*OMEGA, .998*ALPHA)), q0))), 1)
        p, ok1 = self._first(ps, (ps-p0[:, None])/dt, ps-P[:, None], v0, a['translation_m'], S, D*dt)
        r, ok2 = self._first(rs, between(np.broadcast_to(q0[:, None], rs.shape), rs)/dt, between(np.broadcast_to(Q[:, None], rs.shape), rs), w0, a['rotation_rad'], OMEGA, ALPHA*dt)
        if not (ok1.all() and ok2.all()): raise RuntimeError('第 %d 拍手腕指令不可行' % (self.step_n+1))
        wrist = np.concatenate((p, r), -1).astype(np.float32)
        return u, np.clip(q, self.lower, self.upper).astype(np.float32), wrist, vel(wrist).astype(np.float32)

    def filter(self, q):
        """Finger command filter and what the real hand reaches (J1 limits, neighbours), as in the lab and the R3 sidecar."""
        f = self.b.info['finger_filter']; d = q-self.pending; x = self.pending+f['gain']*np.where(np.abs(d) < f['dead'], 0, d); free, closing = f['abduction']
        for h in range(2):
            j = np.arange(20*h+5, 20*h+18, 4); a = np.clip(x[j], -free, free)
            for _ in range(4): half = .5*np.maximum(a[:-1]-a[1:]-closing, 0); a = a-np.r_[half, 0]+np.r_[0, half]
            x[j] = a
        return x.astype(np.float32)

    def step(self, q, qd, wrist, twist, seen):
        if self.step_n is None or self.step_n >= self.total: raise RuntimeError('策略未开始或已执行完')
        f32 = lambda x, s, n: _array(x, s, n, np.float32)
        q = np.clip(_array(q, (40,), '手指角度'), self.range[:, 0]+1e-6, self.range[:, 1]-1e-6).astype(np.float32); wrist = f32(wrist, (2, 7), '手腕'); obs = self.observe(q, f32(qd, (40,), '手指速度'), wrist, f32(twist, (2, 6), '手腕速度'), f32(seen, (4, 2, 7), '方块'))
        raw = self.act(obs); goal = self.goal_frame(); u, fingers, command, tw = self.decode(raw)
        self.pending = self.filter(fingers); self.prior, self.prior_twist = command, tw; self.actions = np.concatenate((u[None], self.actions[:-1])); self.cursor = goal; self.step_n += 1
        return dict(step=self.step_n, obs=obs, action=raw, issued=np.r_[command.ravel(), fingers], cmd=np.r_[command.ravel().astype(float), self.pending.astype(float)], goal=goal)


# ------------------------------------------------------------------ geometry
class Geometry:
    """Frames of the real robot. cal: d435_robot calibration (T_base_left/right_camera, T_simworld_camera), or None = the lab itself."""

    def __init__(self, bundle, cal=None, camera=None):
        d = bundle.d; self.axis, self.anchor, self.zero = d['arm_axis'], d['arm_anchor'], d['arm_zero']; self.W = d['world_from_reference']; self.tcp_from_wrist = d['tcp_from_wrist']
        if cal is None: cam = np.eye(4) if camera is None else rigid(camera); self.base_camera = np.stack([inv(b)@cam for b in d['base']])
        else: cam = rigid(cal['T_simworld_camera'], '相机外参'); self.base_camera = np.stack([rigid(cal[f'T_base_{s}_camera'], s+' 手眼标定') for s in SIDES])
        self.reference_camera = inv(self.W)@cam; self.reference_base = self.reference_camera@inv(self.base_camera)

    def base_wrist(self, side, q):
        T = np.eye(4)
        for w, c, a in zip(self.axis[side], self.anchor[side], q):
            K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]]); E = np.eye(4); E[:3, :3] += np.sin(a)*K+(1-np.cos(a))*(K@K); E[:3, 3] = c-E[:3, :3]@c; T = T@E
        return T@self.zero[side]

    def move(self, shift):
        """The hands really stand this far (2x3 m, reference axes) from where the arm angles put them."""
        self.reference_base = self.reference_base.copy(); self.reference_base[:, :3, 3] += shift; self.base_camera = inv(self.reference_base)@self.reference_camera

    def wrists(self, arm): return np.stack([self.reference_base[s]@self.base_wrist(s, arm[7*s:7*s+7]) for s in range(2)])
    def cube_in_wrists(self, camera_cube, arm): return np.stack([inv(self.base_wrist(s, arm[7*s:7*s+7]))@self.base_camera[s]@camera_cube for s in range(2)])


# ------------------------------------------------------------------ cube input
def box_rotations():
    """The 8 rotations that map the 5x5x10 cm block (long axis z) onto itself."""
    z = [np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]]) for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1))]
    return np.stack(z+[r@np.diag([1., -1., -1.]) for r in z])


class CubeInput:
    """Checked cube poses, one symmetric orientation, paired with the arm joints of the picture time, four-entry history."""

    def __init__(self, geometry, bundle, *, axes=np.eye(3), frame='camera_color_optical_frame', max_age_ms=300., depth=(.25, 1.6), jump=(.06, 1.5, 50., 500.), gap_ms=60., far=.15):
        self.g, self.sym, self.axes, self.frame, self.max_age, self.depth, self.jump, self.gap, self.far = geometry, box_rotations(), np.asarray(axes, float), frame, max_age_ms*MS, depth, jump, gap_ms*MS, far
        self.goal = inv(geometry.reference_camera)@mat(bundle.d['object_ref']); self.arm = [(deque(maxlen=200), deque(maxlen=200)) for _ in SIDES]; self.counts = Counter(); self.reason = '还没有收到方块位姿'; self.clear()

    def clear(self):
        self.poses = deque(maxlen=20); self.last = None; self.odd = []; self.k = 0; self.running = False; self.latency = deque(maxlen=120); self.stamps = deque(maxlen=120); self.restart()

    def restart(self, running=False):
        """Forget the history. running: an episode starts, the orientation chosen for the newest pose is kept from now on."""
        self.history = None; self.stamp = 0; self.held = self.away = 0; self.running = running; self.frame_now = self.last_frame = 0

    def joints(self, side, stamp, q):
        t, v = self.arm[side]
        if t and stamp <= t[-1]:
            if stamp > t[-1]-1000*MS: return
            t.clear(); v.clear()
        t.append(int(stamp)); v.append(np.array(q, float))

    def joints_at(self, stamp):
        out = []
        for t, v in self.arm:
            i = bisect_left(t, stamp)
            if i < len(t) and t[i] == stamp: out.append(v[i]); continue
            if i == 0 or i == len(t) or t[i]-t[i-1] > self.gap: return None
            a = (stamp-t[i-1])/(t[i]-t[i-1]); out.append((1-a)*v[i-1]+a*v[i])
        return np.concatenate(out)

    def pose(self, stamp, p, frame, now):
        """One localizer message. Returns whether it is used."""
        try:
            p = np.asarray(p, float)
            if frame != self.frame: raise ValueError('方块位姿坐标系不是 '+self.frame)
            if p.shape != (7,) or not np.isfinite(p).all() or abs(np.linalg.norm(p[3:])-1) > 1e-2: raise ValueError('方块位姿数值无效')
            if not self.depth[0] <= p[2] <= self.depth[1]: raise ValueError('方块不在相机工作距离内')
            if stamp > now+3*MS: raise ValueError('方块位姿时间戳在未来')
            if self.stamps and stamp <= self.stamps[-1]:
                if stamp > self.stamps[-1]-1000*MS: raise ValueError('方块位姿时间戳重复或倒退')
                self.clear()
            # During an episode the block is in the hands: every completed simulated run stayed within 100 mm of the reference. A find
            # farther away is something else (2026-12-23: a red cable, 310 mm off) and must never reach the policy; without poses it pauses.
            if self.running and np.linalg.norm(p[:3]-self.goal[self.frame_now][:3, 3]) > self.far: self.counts['far'] += 1; self.away += 1; raise ValueError('方块位姿离参考位置超过 %.0f mm，已丢弃' % (1000*self.far))
        except ValueError as e:
            self.counts['invalid'] += 1; self.reason = str(e); return False
        self.stamps.append(int(stamp)); self.latency.append((now-stamp)/MS); T = mat(p); R0 = T[:3, :3]@self.axes
        gap = None if self.last is None else (stamp-self.last[0])/1e9; T[:3, :3] = R0@self.sym[self._orientation(R0, gap)]
        if gap is not None and gap < .5:
            mm, m_s, deg, deg_s = self.jump; L = self.last[1]; far = min(deg+deg_s*gap, 110.) if self.running and gap >= .12 else deg+deg_s*gap   # no block in two hands turns farther in half a second
            if np.linalg.norm(T[:3, 3]-L[:3, 3]) > mm+m_s*gap or np.degrees(angle(T[:3, :3]@L[:3, :3].T)) > far:   # one or two odd poses are dropped, a third agreeing one is believed
                self.odd = [x for x in self.odd if stamp-x[0] < 120*MS and np.linalg.norm(x[1][:3, 3]-T[:3, 3]) < mm]+[(stamp, T)]
                if len(self.odd) < 3: self.counts['jump'] += 1; self.reason = '方块位姿跳变，已丢弃'; return False
        self.odd = []; self.away = 0; self.last = (int(stamp), T); self.last_frame = self.frame_now; self.poses.append(self.last); self.counts['used'] += 1; self.reason = ''; return True

    def _orientation(self, R, gap):
        """Which of the 8 equal orientations of the block is meant. Before an episode: the one nearest the start pose. During an
        episode it stays, except when the localizer itself flips between two pictures (over 60 deg off, another one within 30).
        After a longer gap (2026-12-24 16:35: 0.27 s without a pose in the first turn, then the two ends swapped, 177 deg) the block may have
        turned on meanwhile: compare with the last pose and with that pose carried on as the reference moves, whichever is nearer."""
        off = lambda G: np.degrees(np.arccos(np.clip((np.einsum('ij,nij->n', G, R@self.sym)-1)/2, -1, 1)))
        if not self.running: self.k = int(np.argmin(off(self.goal[0][:3, :3])))
        elif gap is not None and gap < .12:
            a = off(self.last[1][:3, :3]); best = int(np.argmin(a))
            if best != self.k and a[self.k] > 60 and a[best] < 30: self.k = best; self.counts['flip'] += 1
        elif gap is not None:
            L = self.last[1][:3, :3]; on = self.goal[self.frame_now][:3, :3]@self.goal[self.last_frame][:3, :3].T@L
            a = np.minimum(off(L), off(on)); best = int(np.argmin(a))
            if best != self.k and a[self.k] > 60 and a[best] < 45: self.k = best; self.counts['flip'] += 1
        return self.k

    def newest(self):
        """(stamp, camera_cube, arm joints then) of the newest picture that can be paired, or None."""
        for stamp, T in reversed(self.poses):
            q = self.joints_at(stamp)
            if q is not None: return stamp, T, q
        return None

    def check(self, now, limit_ms=None):
        """Empty string when a paired pose is recent enough."""
        got = self.newest(); limit = self.max_age if limit_ms is None else limit_ms*MS
        if got is None: return self.reason or '方块位姿没有对应时刻的机械臂反馈'
        return '' if now-got[0] <= limit else '方块位姿已 %.0f ms 没有更新' % ((now-got[0])/MS)

    def advance(self, now):
        """One control: (4,2,7) newest first. Raises when the cube has not been seen for max_age."""
        why = self.check(now)
        if why: raise RuntimeError(why)
        stamp, T, q = self.newest()
        if self.history is None or stamp > self.stamp:
            self.stamp, self.held = stamp, 0; new = np.stack([pose7(x) for x in self.g.cube_in_wrists(T, q)])
        else: self.held += 1; new = self.history[0]
        self.history = np.repeat(new[None], 4, 0) if self.history is None else np.concatenate((new[None], self.history[:-1])); self.age_ms = (now-self.stamp)/MS
        return self.history

    def error(self, frame=0):
        """mm and degrees of the newest cube from its reference at a frame, in the camera, plus the camera pose."""
        if self.last is None: return None
        T, G = self.last[1], self.goal[frame]
        return dict(stamp=self.last[0], camera=T, mm=float(np.linalg.norm(T[:3, 3]-G[:3, 3])*1000), deg=float(np.degrees(angle(T[:3, :3]@G[:3, :3].T))), offset=T[:3, 3]-G[:3, 3])

    def rate(self):
        t = [x for x in self.stamps if x > self.stamps[-1]-1000*MS] if self.stamps else []
        return (len(t)-1)/((t[-1]-t[0])/1e9) if len(t) > 2 else 0.


# ------------------------------------------------------------------ robot state
class State:
    """Wrists, wrist velocity and finger velocity from consecutive feedback samples; a repeated sample keeps the last velocity."""

    def __init__(self, geometry): self.g = geometry; self.clear()
    def clear(self): self.arm = [None, None]; self.hand = [None, None]; self.twist = np.zeros((2, 6)); self.qd = np.zeros(40); self.wrist = np.zeros((2, 7))

    def update(self, arm, hand, arm_ns, hand_ns):
        for s in range(2):
            t, last = int(arm_ns[s]), self.arm[s]
            if last is None or t-last[0] > 5*MS:
                T = self.g.reference_base[s]@self.g.base_wrist(s, arm[7*s:7*s+7])
                if last is not None and t-last[0] < 100*MS: dt = (t-last[0])/1e9; self.twist[s] = np.r_[(T[:3, 3]-last[1][:3, 3])/dt, between(quat(last[1][:3, :3]), quat(T[:3, :3]))/dt]
                elif last is not None: self.twist[s] = 0
                self.arm[s] = (t, T); self.wrist[s] = pose7(T)
            t, last, q = int(hand_ns[s]), self.hand[s], np.array(hand[20*s:20*s+20], float)
            if last is None or t-last[0] > 5*MS:
                if last is not None: self.qd[20*s:20*s+20] = (q-last[1])/((t-last[0])/1e9) if t-last[0] < 100*MS else 0
                self.hand[s] = (t, q)
        return self.wrist.copy(), self.twist.copy(), self.qd.copy()


class Core:
    """Everything the sidecar needs: feed joints and poses as they arrive, then step() at 50 Hz."""

    def __init__(self, bundle, cal=None, camera=None, correction=None, **cube):
        """correction: measured errors of the robot against its model, {'zero_deg': 40 (real finger angle minus reading), 'hands_mm': 2x3 (real hand minus computed hand, world axes)}.
        The policy sees and commands real angles and places; arms and fingers get them translated back into their own readings.
        'finger_band_deg' (optional): the finger command stays this close to the finger's reading. The motors give their full 1.5 A from 8.6 deg on (third joints 6.1),
        so more distance adds no force and only brings a finger that the block pushes away to the controller's 20 deg stop. The session's own 17.2 deg stay in force."""
        c = correction or {}; self.zero = np.radians(_array(c.get('zero_deg', np.zeros(40)), (40,), '手指零位修正')); mm = _array(c.get('hands_mm', np.zeros((2, 3))), (2, 3), '双手位置修正')
        if abs(self.zero).max() > np.radians(6.) or np.linalg.norm(mm, axis=1).max() > 8.: raise ValueError('修正量过大（手指最多 6°，手最多 8 mm）')
        band = c.get('finger_band_deg'); self.band = None if band is None else np.radians(float(band))
        if band is not None and not 10. <= float(band) <= 17.2: raise ValueError('手指指令范围须在 10° 到 17.2° 之间')
        self.b = bundle if isinstance(bundle, Bundle) else Bundle(bundle); self.g = Geometry(self.b, cal, camera); self.shift = 1e-3*mm@self.g.W[:3, :3]; self.g.move(self.shift); self.policy = Policy(self.b); self.cube = CubeInput(self.g, self.b, **cube); self.state = State(self.g); self.total = self.b.total

    def reset(self, pending=None): self.pending = None if pending is None else np.asarray(pending, float)+self.zero; self.started = False; self.cube.restart(True); self.state.clear()
    def stop(self): self.cube.restart(False)

    def step(self, arm, hand, arm_ns, hand_ns, now):
        wrist, twist, qd = self.state.update(arm, hand, arm_ns, hand_ns); read = np.asarray(hand, float); hand = read+self.zero
        seen = self.cube.advance(now)
        if not self.started: self.policy.reset(wrist, twist, hand, self.pending); self.started = True
        out = self.policy.step(hand, qd, wrist, twist, seen); self.cube.frame_now = min(int(out['goal']), len(self.cube.goal)-1)
        if self.zero.any() or self.shift.any():
            c = out['cmd'].copy(); c[0:3] -= self.shift[0]; c[7:10] -= self.shift[1]; c[14:] = np.clip(c[14:]-self.zero, self.policy.lower, self.policy.upper); out['cmd'] = c
        if self.band is not None: c = out['cmd'].copy(); c[14:] = np.clip(c[14:], read-self.band, read+self.band); out['cmd'] = c
        return dict(out, wrist=wrist, twist=twist, qd=qd, seen=seen.copy(), cube_age_ms=self.cube.age_ms, cube_held=self.cube.held, cube_stamp=self.cube.stamp)
