"""Fixed-workspace point-cloud Students (fixed_workspace_20261219 design, section 5).

Both point clouds are voxelised in ONE fixed grid of the reference frame W (= the A13 simulation world): 40 x 24 x 32
cells of 12.5 mm centred on c_A = (0, -14, -20) mm, i.e. [-250,250) x [-164,136) x [-220,180) mm. The grid never
moves with the goal, the object or the wrists. Per cloud 7 channels: count/4, mean sub-cell offset (3), mean RGB (3).

arch 'D' (S1-D): 17-channel early fusion [current 7 | target 7 | fixed cell-centre coordinates 3], one shared dense
    Conv3d trunk 32 -> 64 -> 128 -> 128 -> 256 (5 x 3 x 4), masked max + mean pooling over the current-occupied and
    the target-occupied cells separately (masks downsampled by 2^3 OR at every stride 2), 1024 -> 480.
arch 'A' (S1-A): two independent 7-channel CNNs, each downsampled three times to 5 x 3 x 4 x 192, flattened and
    projected to 320 (current) and 160 (target).
Everything after the 480-d visual feature is the R8 Student: fusion with the 667-d encoder (gt16 layer 1), GRU with
both wrists, zero-initialised projection added to the gt16 pre-activation, gt16 layers 2-4, tanh. No object state is
ever an input. Training augmentation (current cloud only): R8 per-frame jitter / point drop, plus one fixed 0-3 mm
whole-cloud translation per training sequence (W01c extrinsic augmentation; off online)."""
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

KEEP = np.r_[0:110, 143:210, 225:351, 369:430, 442:745]
WRIST = slice(80, 110)   # inside the 667 kept columns: wrist pose6 x2 (80:98) and wrist twist x2 (98:110)
GRID = (40, 24, 32)      # x, y, z cells
CELL = .0125
C_A = (0., -.014, -.020)  # fixed grid centre in W (m)
COORD_SCALE = (250., 150., 200.)  # mm; coordinate channels = (cell centre - c_A) / scale
N_HAND, N_BOX = 768, 256
EXT_MAX = .003  # per-sequence whole-cloud translation, uniform 0-3 mm, uniform direction


class CloudTemplate(nn.Module):
    """Fixed surface samples (s0_e2e_1218/cloud.py: 384 per hand, 256 on the cube), XYZRGB, no class labels."""

    def __init__(self, geom_index, hand_local, box_local, box_rgb):
        super().__init__()
        self.register_buffer('gi', torch.as_tensor(geom_index, dtype=torch.long))
        self.register_buffer('hand', torch.as_tensor(hand_local, dtype=torch.float32))
        self.register_buffer('box', torch.as_tensor(box_local, dtype=torch.float32))
        self.register_buffer('box_rgb', torch.as_tensor(box_rgb, dtype=torch.float32))

    @staticmethod
    def quat_mat(q):  # xyzw
        x, y, z, w = q.unbind(-1)
        return torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)), -1).unflatten(-1, (3, 3))

    def hands(self, geo):
        g = geo[:, self.gi]  # (B,768,12)
        R = g[..., 3:].unflatten(-1, (3, 3))
        return torch.einsum('bnij,nj->bni', R, self.hand) + g[..., :3]

    def box_points(self, pose):
        return self.box @ self.quat_mat(pose[:, 3:]).transpose(-1, -2) + pose[:, None, :3]

    def current(self, geo, obj):
        """geo (B,54,12) xpos+xmat, obj (B,7) -> (B,1024,6); hand points first (768), then the cube (256)."""
        xyz = torch.cat((self.hands(geo), self.box_points(obj)), 1)
        rgb = torch.cat((xyz.new_full((len(xyz), N_HAND, 3), .65), self.box_rgb.expand(len(xyz), -1, -1)), 1)
        return torch.cat((xyz, rgb), -1)

    def target(self, goal):
        return torch.cat((self.box_points(goal), self.box_rgb.expand(len(goal), -1, -1)), -1)


def cell_index(xyz):
    """W points (..., 3) in m -> float grid coordinate u (cell i spans [i, i+1))."""
    c = torch.tensor(C_A, device=xyz.device, dtype=xyz.dtype)
    half = torch.tensor(GRID, device=xyz.device, dtype=xyz.dtype) / 2
    return (xyz - c) / CELL + half


def voxelize(pc, weight=None):
    """pc (B,N,6) W XYZRGB -> (B,X,Y,Z,7) float32: occupancy count/4, mean sub-cell offset (u - floor(u) - 0.5), mean
    RGB. Points outside [0,N) on any axis (or weight False) are dropped. Also returns the number of dropped
    in-weight points per frame (out-of-grid count)."""
    B, N, _ = pc.shape
    X, Y, Z = GRID
    dims = torch.tensor(GRID, device=pc.device, dtype=pc.dtype)
    u = cell_index(pc[..., :3])
    idx = u.floor()
    inside = ((idx >= 0) & (idx < dims)).all(-1)
    valid = torch.ones_like(inside) if weight is None else weight
    out_cnt = (valid & ~inside).sum(1)
    inside = inside & valid
    idx = idx.long().clamp_min(0)
    idx = torch.minimum(idx, (dims - 1).long())
    flat = (idx[..., 0] * Y + idx[..., 1]) * Z + idx[..., 2] + torch.arange(B, device=pc.device)[:, None] * (X * Y * Z)
    w = inside.to(pc.dtype)[..., None]
    feat = torch.cat((torch.ones_like(u[..., :1]), u - idx - .5, pc[..., 3:]), -1) * w  # (B,N,7)
    out = pc.new_zeros(B * X * Y * Z, 7)
    out.index_add_(0, flat.reshape(-1), feat.reshape(-1, 7))
    out[:, 1:] /= out[:, :1].clamp_min(1)
    out[:, :1] /= 4
    return out.view(B, X, Y, Z, 7), out_cnt


def voxelize_pair_s2d(pc, keep, tg):
    """Training/inference fast path. Current cloud pc (M,N,6) (+ keep mask) and target cloud tg (M,K,6) -> one
    float32 buffer (M, X/2, Y/2, Z/2, 8, 14) in space-to-depth order (2x2x2 block, then sub-cell (sx,sy,sz), then
    channels [current 7 | target 7]); exactly the cells / values of voxelize() rearranged, so that the first
    2^3 / stride-2 layer is a plain matrix product without a copy."""
    M = len(pc)
    X, Y, Z = GRID
    X2, Y2, Z2 = X // 2, Y // 2, Z // 2
    dims = torch.tensor(GRID, device=pc.device, dtype=pc.dtype)
    pts = torch.cat((pc, tg), 1)
    n_c = pc.shape[1]
    u = cell_index(pts[..., :3])
    idx = u.floor()
    inside = ((idx >= 0) & (idx < dims)).all(-1)
    if keep is not None:
        inside[:, :n_c] &= keep
    idx = idx.long().clamp_min(0)
    idx = torch.minimum(idx, (dims - 1).long())
    b_ = idx // 2
    s_ = idx % 2
    flat = (((b_[..., 0] * Y2 + b_[..., 1]) * Z2 + b_[..., 2]) * 8 + (s_[..., 0] * 4 + s_[..., 1] * 2 + s_[..., 2]))
    flat = flat + torch.arange(M, device=pc.device)[:, None] * (X * Y * Z)
    f7 = torch.cat((torch.ones_like(u[..., :1]), u - idx - .5, pts[..., 3:]), -1) * inside.to(pc.dtype)[..., None]
    out = pc.new_zeros(M * X * Y * Z, 2, 7)
    oc = out[:, 0]
    ot = out[:, 1]
    oc.index_add_(0, flat[:, :n_c].reshape(-1), f7[:, :n_c].reshape(-1, 7))
    ot.index_add_(0, flat[:, n_c:].reshape(-1), f7[:, n_c:].reshape(-1, 7))
    cnt = out[:, :, :1]
    out[:, :, 1:] /= cnt.clamp_min(1)
    out[:, :, :1] /= 4
    return out.view(M, X2, Y2, Z2, 8, 14)


def coord_s2d(device, dtype):
    """coord_channels() in the space-to-depth order of voxelize_pair_s2d: (X/2, Y/2, Z/2, 8, 3)."""
    key = ('s2d', device, dtype)
    if key not in _COORD:
        c = coord_channels(device, dtype)
        X, Y, Z = GRID
        _COORD[key] = c.reshape(X // 2, 2, Y // 2, 2, Z // 2, 2, 3).permute(0, 2, 4, 1, 3, 5, 6) \
            .reshape(X // 2, Y // 2, Z // 2, 8, 3).contiguous()
    return _COORD[key]


_COORD = {}


def coord_channels(device, dtype):
    """(X,Y,Z,3): cell-centre position minus c_A in mm, divided by (250,150,200) per axis. Content-independent."""
    key = (device, dtype)
    if key not in _COORD:
        ax = [((torch.arange(n, device=device, dtype=torch.float64) + .5) - n / 2) * CELL * 1000 / s
              for n, s in zip(GRID, COORD_SCALE)]
        _COORD[key] = torch.stack(torch.meshgrid(*ax, indexing='ij'), -1).to(dtype)
    return _COORD[key]


def augment(pc, jitter_m=.0023, drop_max=.2, p=.4, gen=None):
    """Per-frame: with prob p add N(0, jitter) per axis (~4 mm RMS 3D); with prob p drop U(0,drop_max) of points."""
    B, N, _ = pc.shape
    r = torch.rand(B, 3, device=pc.device, generator=gen)
    j = (r[:, 0] < p).to(pc.dtype)[:, None, None]
    pc = torch.cat((pc[..., :3] + j * torch.randn(B, N, 3, device=pc.device, generator=gen) * jitter_m, pc[..., 3:]), -1)
    frac = torch.where(r[:, 1] < p, r[:, 2] * drop_max, torch.zeros_like(r[:, 2]))
    keep = torch.rand(B, N, device=pc.device, generator=gen) >= frac[:, None]
    return pc, keep


def sequence_shift(B, device, gen=None, max_m=EXT_MAX):
    """One fixed whole-cloud translation per training sequence: uniform direction, magnitude U(0, max_m)."""
    v = torch.randn(B, 3, device=device, generator=gen)
    v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    return v * torch.rand(B, 1, device=device, generator=gen) * max_m


class Patch(nn.Module):
    """2^3 kernel, stride 2, no padding, + ELU, on channels-last grids (M,X,Y,Z,C). Implemented as space-to-depth +
    Linear(8C -> cout): the same function class as nn.Conv3d(C, cout, 2, 2) (non-overlapping 2^3 blocks), but a plain
    GEMM (cuDNN ran the 17-channel 2^3 convolution ~10x slower than its FLOPs)."""

    def __init__(self, cin, cout):
        super().__init__()
        self.lin = nn.Linear(8 * cin, cout)

    def forward(self, x):
        M, X, Y, Z, C = x.shape
        x = x.reshape(M, X // 2, 2, Y // 2, 2, Z // 2, 2, C).permute(0, 1, 3, 5, 2, 4, 6, 7)
        return F.elu(self.lin(x.reshape(M, X // 2, Y // 2, Z // 2, 8 * C)))

    def s2d(self, x):
        """x already in space-to-depth order (M, X/2, Y/2, Z/2, 8C)."""
        return F.elu(self.lin(x))


class Conv(nn.Module):
    """3^3 kernel, padding 1, stride s, + ELU, on channels-last grids (M,X,Y,Z,C) (channels_last_3d Conv3d)."""

    def __init__(self, cin, cout, s=1):
        super().__init__()
        self.conv = nn.Conv3d(cin, cout, 3, s, padding=1)

    def forward(self, x):
        return F.elu(self.conv(x.permute(0, 4, 1, 2, 3))).permute(0, 2, 3, 4, 1)


class EarlyFusionD(nn.Module):
    """S1-D: 17 x 40x24x32 -> 2^3/2 32 -> 3^3 64 -> 2^3/2 128 -> 3^3 128 -> 2^3/2 256 (5x3x4); masked max+mean per
    source -> 1024 -> 480."""

    def __init__(self, out=480):
        super().__init__()
        self.body = nn.Sequential(Patch(17, 32), Conv(32, 64), Patch(64, 128), Conv(128, 128), Patch(128, 256))
        self.head = nn.Sequential(nn.Linear(4 * 256, out), nn.ELU())
        self.out = out

    @staticmethod
    def masks(vc, vt):
        """Occupancy masks (count > 0) of each source, downsampled by 2^3 logical OR three times -> (M,2,5,3,4)."""
        m = torch.stack((vc[..., 0] > 0, vt[..., 0] > 0), 1).float()
        levels = [m]
        for _ in range(3):
            m = F.max_pool3d(m, 2, 2)
            levels.append(m)
        return levels

    def trunk(self, v):
        """(M,X,Y,Z,17) -> (M,5,3,4,256) channels-last."""
        return self.body(v)

    @staticmethod
    def pool(feat, mask):
        """feat (M,C,5,3,4) float, mask (M,5,3,4) {0,1} -> (M,2C) [masked max, masked mean]; zeros for empty groups."""
        f = feat.flatten(2)
        m = mask.flatten(1)[:, None].bool()
        n = m.sum(-1)
        mx = f.masked_fill(~m, float('-inf')).amax(-1)
        mx = torch.where(n > 0, mx, torch.zeros_like(mx))
        mean = (f * m).sum(-1) / n.clamp_min(1)
        return torch.cat((mx, mean), -1)

    def readout(self, feat, mfin):
        """feat (M,C,5,3,4)."""
        feat = feat.float()
        pc = self.pool(feat, mfin[:, 0])
        pt = self.pool(feat, mfin[:, 1])
        out = self.head(torch.cat((pc, pt), -1))
        both_empty = (mfin.flatten(1).sum(-1) == 0)[:, None]
        return torch.where(both_empty, torch.zeros_like(out), out)


class LateFusionA(nn.Module):
    """S1-A: current 7 -> 48 (2^3/2) -> 64 -> 128 (3^3/2) -> 128 -> 192 (3^3/2) = 5x3x4x192 -> 320;
    target 7 -> 32 (2^3/2) -> 64 -> 128 (3^3/2) -> 192 (3^3/2) = 5x3x4x192 -> 160."""

    def __init__(self):
        super().__init__()
        self.cur = nn.Sequential(Patch(7, 48), Conv(48, 64), Conv(64, 128, 2), Conv(128, 128), Conv(128, 192, 2))
        self.tgt = nn.Sequential(Patch(7, 32), Conv(32, 64), Conv(64, 128, 2), Conv(128, 192, 2))
        self.cur_head = nn.Sequential(nn.Flatten(), nn.Linear(192 * 60, 320), nn.ELU())
        self.tgt_head = nn.Sequential(nn.Flatten(), nn.Linear(192 * 60, 160), nn.ELU())
        self.out = 480


class Student(nn.Module):
    def __init__(self, template, arch='D', hidden=256):
        super().__init__()
        assert arch in ('D', 'A')
        self.arch = arch
        self.template = template
        self.register_buffer('mean', torch.zeros(667))
        self.register_buffer('std', torch.ones(667))
        self.enc = nn.Linear(667, 1024)           # <- gt16 net.0 [:, KEEP]
        self.vis = EarlyFusionD() if arch == 'D' else LateFusionA()
        self.fuse = nn.Sequential(nn.Linear(480 + 1024, 384), nn.ELU(), nn.Linear(384, 256), nn.LayerNorm(256),
                                  nn.ELU())
        self.wrist = nn.Sequential(nn.Linear(30, 64), nn.ELU())
        self.gru = nn.GRU(256 + 64, hidden, batch_first=True)
        self.proj = nn.Linear(hidden + 256, 1024)  # zero-init: added to the 1024 pre-activation
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)
        self.head = nn.Sequential(nn.ELU(), nn.Linear(1024, 512), nn.ELU(), nn.Linear(512, 256), nn.ELU(),
                                  nn.Linear(256, 52))  # <- gt16 net.2, net.4, net.6
        self.hidden = hidden

    def channels_last(self):
        for m in self.vis.modules():
            if isinstance(m, nn.Conv3d):
                m.to(memory_format=torch.channels_last_3d)
        return self

    def from_teacher(self, teacher):
        sd = teacher.state_dict()
        keep = torch.as_tensor(KEEP)
        with torch.no_grad():
            self.mean.copy_(sd['norm.mean'][keep])
            self.std.copy_(torch.sqrt(sd['norm.var'][keep] + teacher.norm.eps ** 2))
            self.enc.weight.copy_(sd['net.0.weight'][:, keep])
            self.enc.bias.copy_(sd['net.0.bias'])
            for mine, theirs in ((1, 2), (3, 4), (5, 6)):
                self.head[mine].weight.copy_(sd[f'net.{theirs}.weight'])
                self.head[mine].bias.copy_(sd[f'net.{theirs}.bias'])
        return self

    def teacher_params(self):
        return [*self.enc.parameters(), *self.head.parameters()]

    def new_params(self):
        t = {id(p) for p in self.teacher_params()}
        return [p for p in self.parameters() if id(p) not in t]

    # ------------------------------------------------------------------------------------------------ inputs
    def grids(self, geo, obj, goal, aug=False, gen=None, cur_override=None, tgt_override=None, shift=None):
        """-> vc, vt (M,X,Y,Z,7) float32 voxel grids of the current mixed cloud and the target cloud, out-of-grid
        point counts (cur, tgt). shift (M,3): whole-current-cloud translation (training extrinsic augmentation)."""
        pc = self.template.current(geo, obj) if cur_override is None else cur_override
        if shift is not None:
            pc = torch.cat((pc[..., :3] + shift[:, None], pc[..., 3:]), -1)
        keep = None
        if aug:
            pc, keep = augment(pc, gen=gen)
        tg = self.template.target(goal) if tgt_override is None else tgt_override
        vc, oc = voxelize(pc, keep)
        vt, ot = voxelize(tg)
        return vc, vt, oc, ot

    def encode(self, vc, vt, return_trunk=False, inner_ckpt=None):
        """Voxel grids -> (M,480) visual feature (and, for D, the pre-pooling trunk feature + final masks)."""
        dt = torch.bfloat16 if vc.is_cuda else vc.dtype
        ckpt = (self.training and torch.is_grad_enabled()) if inner_ckpt is None else inner_ckpt
        from torch.utils.checkpoint import checkpoint
        run = (lambda f, v: checkpoint(f, v, use_reentrant=False)) if ckpt else (lambda f, v: f(v))
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=vc.is_cuda):
            if self.arch == 'D':
                M = len(vc)
                coord = coord_channels(vc.device, vc.dtype).expand(M, -1, -1, -1, -1)
                v = torch.cat((vc, vt, coord), -1).to(dt)  # (M,X,Y,Z,17) channels-last
                feat = run(self.vis.trunk, v).permute(0, 4, 1, 2, 3)  # (M,256,5,3,4)
                mfin = self.vis.masks(vc, vt)[-1]
                with torch.autocast('cuda', enabled=False):
                    out = self.vis.readout(feat, mfin)
                return (out, feat, mfin) if return_trunk else out
            a = run(self.vis.cur, vc.to(dt))  # (M,5,3,4,192)
            b = run(self.vis.tgt, vt.to(dt))
            out = torch.cat((self.vis.cur_head(a), self.vis.tgt_head(b)), -1).float()
            return (out, (a, b), None) if return_trunk else out

    CHUNK = 1024

    def _enc_chunk(self, pc, keep, tg):
        """Fast path (space-to-depth voxel layout); same values as encode(*grids()) (checked in checks/w01.py)."""
        v = voxelize_pair_s2d(pc, keep, tg)  # (M,X2,Y2,Z2,8,14) float32
        M, X2, Y2, Z2 = v.shape[:4]
        dt = torch.bfloat16 if v.is_cuda else v.dtype
        occ = v[..., 0::7] > 0  # (M,X2,Y2,Z2,8,2)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=v.is_cuda):
            if self.arch == 'D':
                x = torch.empty(M, X2, Y2, Z2, 8, 17, device=v.device, dtype=dt)
                x[..., :14] = v
                x[..., 14:] = coord_s2d(v.device, v.dtype)
                del v
                body = self.vis.body
                h = body[0].s2d(x.view(M, X2, Y2, Z2, 136))
                for layer in body[1:]:
                    h = layer(h)
                m = occ.any(4).permute(0, 4, 1, 2, 3).float()  # (M,2,X2,Y2,Z2): level x2
                m = F.max_pool3d(F.max_pool3d(m, 2, 2), 2, 2)
                with torch.autocast('cuda', enabled=False):
                    return self.vis.readout(h.permute(0, 4, 1, 2, 3), m)
            xc = v[..., :7].to(dt).reshape(M, X2, Y2, Z2, 56)
            xt = v[..., 7:].to(dt).reshape(M, X2, Y2, Z2, 56)
            del v
            a = self.vis.cur[0].s2d(xc)
            for layer in self.vis.cur[1:]:
                a = layer(a)
            b = self.vis.tgt[0].s2d(xt)
            for layer in self.vis.tgt[1:]:
                b = layer(b)
            return torch.cat((self.vis.cur_head(a), self.vis.tgt_head(b)), -1).float()

    def encode_points(self, pc, keep, tg):
        """Points -> (M,480). Frames are processed in chunks of CHUNK; in training each chunk (voxelisation
        included) is activation-checkpointed, so only the point clouds are kept for the backward pass (the dense
        40x24x32 grids of ~10k frames would not fit otherwise). Same arithmetic as grids() + encode()."""
        M = len(pc)
        ckpt = self.training and torch.is_grad_enabled()
        outs = []
        for i in range(0, M, self.CHUNK):
            sl = slice(i, i + self.CHUNK)
            k = None if keep is None else keep[sl]
            if ckpt:
                from torch.utils.checkpoint import checkpoint
                outs.append(checkpoint(self._enc_chunk, pc[sl], k, tg[sl], use_reentrant=False))
            else:
                outs.append(self._enc_chunk(pc[sl], k, tg[sl]))
        return torch.cat(outs) if len(outs) > 1 else outs[0]

    def visual(self, x, geo, obj, goal, aug=False, gen=None, cur_override=None, tgt_override=None, center=None,
               shift=None):
        """Per-frame features. x (M,667) raw, geo (M,54,12), obj/goal (M,7). `center` is accepted for API
        compatibility with the R8 harness and ignored: the grid is fixed in W (freeze_center = identity)."""
        pc = self.template.current(geo, obj) if cur_override is None else cur_override
        if shift is not None:
            pc = torch.cat((pc[..., :3] + shift[:, None], pc[..., 3:]), -1)
        keep = None
        if aug:
            pc, keep = augment(pc, gen=gen)
        tg = self.template.target(goal) if tgt_override is None else tgt_override
        v = self.encode_points(pc, keep, tg)
        xn = (x - self.mean) / self.std
        pre = self.enc(xn)  # teacher layer-1 pre-activation (667 columns)
        f = self.fuse(torch.cat((v.float(), F.elu(pre)), -1))
        return f, xn, pre

    def forward(self, x, geo, obj, goal, h0=None, aug=False, gen=None, cur_override=None, tgt_override=None,
                center=None):
        """x (B,T,667), geo (B,T,54,12), obj/goal (B,T,7) -> actions (B,T,52), h."""
        B, T = x.shape[:2]
        fl = lambda v: None if v is None else v.flatten(0, 1)
        shift = None
        if aug:  # one fixed translation per sequence, applied to all its frames (warm-up rows included)
            shift = sequence_shift(B, x.device, gen)[:, None].expand(B, T, 3).flatten(0, 1)
        f, xn, pre = self.visual(fl(x), fl(geo), fl(obj), fl(goal), aug, gen, fl(cur_override), fl(tgt_override),
                                 None, shift)
        f, xn, pre = f.unflatten(0, (B, T)), xn.unflatten(0, (B, T)), pre.unflatten(0, (B, T))
        w = self.wrist(xn[..., WRIST])
        h, hn = self.gru(torch.cat((f, w), -1), h0)
        # policy input = teacher-initialised skip (667 -> 1024) + zero-init projection of [GRU state, fused feature]
        pre = pre + self.proj(torch.cat((h, f), -1))
        return torch.tanh(self.head(pre)), hn


def load_student(path, device='cuda'):
    ck = torch.load(path, map_location=device, weights_only=False)
    st = Student(CloudTemplate(**ck['template']), arch=ck['arch']).to(device)
    st.load_state_dict(ck['state'])
    return st.eval().channels_last(), ck


def build_template(model):
    """Surface samples of both hands and the cube (cloud.py, seed 1217) in local frames, from the compiled scene."""
    from types import SimpleNamespace
    from cloud import Cloud
    c = Cloud(SimpleNamespace(batch=SimpleNamespace(physics=SimpleNamespace(model=model))))
    pos = {g: k for k, g in enumerate(hand_geoms(model))}
    g = model.geom('cube1_collision')
    assert np.allclose(g.pos, 0) and np.allclose(g.quat, [1, 0, 0, 0])
    return dict(geom_index=np.array([pos[g] for g in c.geom]), hand_local=c.local, box_local=c.box,
                box_rgb=c.template[768:1024, 3:6])


def hand_geoms(model):
    ids = [i for prefix in ('l_visual_', 'r_visual_') for i in range(model.ngeom) if model.geom(i).name.startswith(prefix)]
    assert len(ids) == 54
    return ids


class StudentPolicy:
    """The Student in the robustness suite (one native world on the CPU). It sees the 667 columns without object
    state, the hand and cube clouds (the cube as late as the suite asks for) and the target cloud."""

    def __init__(self, path):
        self.net, self.ck = load_student(path, 'cpu')
        self.net.requires_grad_(False)

    def begin(self, env):
        self.env, self.h = env, None
        self.ids = hand_geoms(env.batch.physics.model)

    def simulation_action(self, obs):
        from dexgym.tasks.direct.bimanual_hoi_s0.mdp import held, next_goal_index
        from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_observation import V1GActor
        e, d = self.env, self.env.batch.physics.data[0]
        geo = torch.as_tensor(np.concatenate((d.geom_xpos[self.ids], d.geom_xmat[self.ids]), 1), dtype=torch.float32)
        cube = e.perception.perceive(e._state, e.perception_state, e.progress.steps).object_pose
        goal = e._goal(next_goal_index(e.progress, e.limit(e.progress.cursor)), held(e.progress)).object_pose
        x = V1GActor.simulation_input(obs)[:, KEEP]
        a, self.h = self.net(x[:, None], geo[None, None], cube[:, None].float(), goal[:, None].float(), self.h)
        return a[:, 0]
