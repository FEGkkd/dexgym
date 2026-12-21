"""L4 DAgger replay. Put the unchanged s0_fixed_1219 on PYTHONPATH.

Only camera inputs use historical geometry. A stored row, including one
with k < 0, advances the segment's own 50 Hz clock. Frame numbers and
noise seeds can recur in other jobs, so neither is a cache identity.
Running this file directly performs only the CPU replay self-check.
"""
import json
from pathlib import Path
import time

import numpy as np
import torch

from l4_common import clock_for, sensor_seed
from observer import policy_step
from timing import DT, _interpolate
from train import Data as Stage1Data


def _segment_index(job, k, warm, row0, frame0):
    """Compile timing._sample's two brackets per exposure, once per segment."""
    n = len(k)
    nw = job['camera']['warm']
    c = clock_for(job)
    if not (0 <= nw < n <= len(c) and np.array_equal(k, np.arange(n) - nw)
            and np.array_equal(warm, k < 0)):
        raise ValueError(f"job {job['id']}: invalid warm prefix, control order or camera length")
    if c.overrun[:n].any():
        raise IndexError(f"job {job['id']}: insufficient camera history")
    # First arrival within this segment. A random cut may open on a repeat.
    fresh = ~c.repeat[:n]
    first = np.flatnonzero(fresh)
    control_to_frame = np.cumsum(fresh) - 1 + frame0
    times = np.stack((c.depth_ms[first], c.rgb_ms[first]), axis=1) / DT
    # At a true reset only, clamp pre-zero exposures to the first stored pose.
    at = np.clip(times, 0., first[:, None])
    lo = np.floor(at).astype(np.int64)
    hi = np.ceil(at).astype(np.int64)
    if np.any(lo < first[:, None] - c.history):
        raise IndexError(f"job {job['id']}: exposure predates available geometry")
    return dict(owner=control_to_frame, pair=np.stack((lo, hi), axis=-1) + row0,
                frac=at - lo, frame=c.frame[first],
                seed=np.full(len(first), sensor_seed(job), dtype=np.int64))


class Data(Stage1Data):
    """Append complete rounds in shard order. Optional cache is CPU float32.

    cache_mib bounds the persistent cloud payload. Slots are immutable,
    assigned on first use until full. Hits never trigger a render or a
    lossy conversion. Uncached frames are still deduplicated per batch.
    """
    def __init__(self, sensor, device='cuda', store='cpu', trunc=None, cache_mib=0):
        super().__init__(device=device, store=store, trunc=trunc)
        self.sensor = sensor
        self.index = {}
        self.job_ids = set()
        if cache_mib < 0:
            raise ValueError('negative cloud cache size')
        capacity = int(cache_mib * 2**20) // (sensor.points * 6 * 4)
        self.cache = np.empty((capacity, sensor.points, 6), np.float32)
        self.slot = np.empty(0, np.int64)
        self.cached = self.rendered = self.hits = 0

    def add_files(self, files, tag):
        files = sorted(Path(f) for f in files)
        if len({f.parent for f in files}) != 1:
            raise ValueError('expected one nonempty round directory per add_files')
        jobs = json.loads((files[0].parent / 'jobs.json').read_text())
        by_id = {j['id']: j for j in jobs}
        if len(by_id) != len(jobs):
            raise ValueError('duplicate job IDs in jobs.json')
        row0, frame0 = self.n, len(self.slot)
        parts, seen = [], set()
        for path in files:
            with np.load(path, allow_pickle=False) as z:
                ids, k, warm = z['job'], z['k'], z['warm']
                if ids.shape != (len(k),) or warm.shape != ids.shape or warm.dtype != np.bool_:
                    raise ValueError(f'{path}: malformed control columns')
                if not len(ids):
                    continue
                bounds = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1], True])
                for a, b in zip(bounds[:-1], bounds[1:]):
                    jid = int(ids[a])
                    if jid not in by_id or jid in seen or jid in self.job_ids:
                        raise ValueError(f'{path}: unknown or split job {jid}')
                    seen.add(jid)
                    part = _segment_index(by_id[jid], k[a:b], warm[a:b], row0, frame0)
                    parts.append(part)
                    row0 += b - a
                    frame0 += len(part['frame'])
        if not parts:
            raise ValueError('round contains no recorded segments')
        # Reuse Stage 1 KEEP, truncation, segment offsets and dataset accounting.
        count = super().add_files(files, tag)
        if self.n != row0 or any(len(v) != row0 for v in self.t.values()):
            raise ValueError('shard length changed or fields are misaligned')
        for name in parts[0]:
            old = [self.index[name]] if name in self.index else []
            self.index[name] = np.concatenate(old + [p[name] for p in parts])
        self.job_ids.update(seen)
        self.slot = np.r_[self.slot, np.full(frame0 - len(self.slot), -1, np.int64)]
        self.starts = self.ss.cpu().numpy()
        self.ends = self.se.cpu().numpy()
        return count

    def _rows(self, fields, idx):
        rows = torch.as_tensor(idx, device=self.t['x'].device)
        return {name: self.t[name][rows].to(self.dev) for name in fields}

    def _render(self, ids):
        # [M, depth/RGB, left/right] -> [2M, 2]. Transfer only endpoints.
        v = self._rows(('geo', 'obj'), self.index['pair'][ids].reshape(-1, 2))
        frac = torch.as_tensor(self.index['frac'][ids].reshape(-1), device=self.dev)
        rows = torch.arange(len(frac), device=self.dev)
        g, o = _interpolate(v['geo'], v['obj'], rows, 0, 1, frac)
        e = dict(frame=torch.as_tensor(self.index['frame'][ids], device=self.dev),
                 geo_d=g[0::2], geo_rgb=g[1::2], obj_d=o[0::2], obj_rgb=o[1::2])
        self.rendered += len(ids)
        return self.sensor.timed(e, self.index['seed'][ids])['cloud']

    @torch.no_grad()
    def _cloud(self, idx):
        unique, inverse = np.unique(self.index['owner'][idx].ravel(), return_inverse=True)
        slot = self.slot[unique]
        hits = slot >= 0
        self.hits += int(hits.sum())
        if hits.all():
            clouds = torch.from_numpy(self.cache[slot]).to(self.dev)
        else:
            miss = unique[~hits]
            fresh = self._render(miss)
            n = min(len(miss), len(self.cache) - self.cached)
            if n:
                end = self.cached + n
                self.cache[self.cached:end] = fresh[:n].cpu().numpy()
                self.slot[miss[:n]] = np.arange(self.cached, end)
                self.cached = end
            if hits.any():
                clouds = fresh.new_empty((len(unique), *fresh.shape[1:]))
                take = torch.as_tensor(hits, device=self.dev)
                clouds[take] = torch.from_numpy(self.cache[slot[hits]]).to(self.dev)
                clouds[~take] = fresh
            else:
                clouds = fresh
        return clouds.index_select(0, torch.as_tensor(inverse, device=self.dev)).unflatten(0, idx.shape)

    def gather(self, starts, L, burn=8):
        """Explicit global row starts -> (batch, mask). Pad with the last own row."""
        if torch.is_tensor(starts):
            starts = starts.cpu().numpy()
        s = np.asarray(starts)
        if (s.ndim != 1 or not s.size or s.dtype.kind not in 'iu' or L < 1 or burn < 0
                or np.any(s < 0) or np.any(s >= self.n)):
            raise IndexError('invalid window starts, length or burn')
        ss, se = self.starts[s], self.ends[s]
        t = np.arange(L)
        idx = s.astype(np.int64)[:, None] + t
        valid = (idx < se[:, None]) & ((t >= burn) | (s == ss)[:, None])
        idx = np.minimum(idx, se[:, None] - 1)
        b = self._rows(('x', 'goal', 'a_t', 'warm'), idx)
        mask = torch.as_tensor(valid, device=self.dev) & ~b.pop('warm')
        b['cloud'] = self._cloud(idx)
        return b, mask

    def batch(self, B, L, burn, gen):
        """Stage 1 frame-uniform mixture over all rounds, 15% segment starts."""
        if self.n == 0 or B < 1 or not 0 <= burn < L:
            raise ValueError('empty dataset or invalid batch size/window/burn')
        i = torch.randint(self.n, (B,), device=gen.device, generator=gen).cpu().numpy()
        at_start = (torch.rand(B, device=gen.device, generator=gen) < .15).cpu().numpy()
        ss, se = self.starts[i], self.ends[i]
        starts = np.minimum(np.where(at_start, ss, i), np.maximum(ss, se - L))
        return self.gather(starts, L, burn)


def _error(model, b):
    # policy_step uses cur_override and aug=False. The target remains complete.
    action, _ = policy_step(model, b['x'], b['goal'], b['cloud'])
    return action - b['a_t']


def train(model, opt, data, steps, B=416, L=24, burn=8, warmup=200, seed=0,
          log=None, every=250, huber=None):
    """Stage 1 optimizer schedule, clipping and action loss with L4 observations."""
    gen = torch.Generator(device=data.dev).manual_seed(seed)
    model.train()
    hist, run, t0 = [], 0., time.time()
    for it in range(steps):
        f = min(1., (it + 1) / warmup) * (.5 * (1 + np.cos(np.pi * it / steps)) * .9 + .1)
        for g in opt.param_groups:
            g['lr'] = g['base'] * f
        b, mask = data.batch(B, L, burn, gen)
        count = mask.sum()
        if not count:
            raise ValueError('no live action labels in sampled batch')
        opt.zero_grad(set_to_none=True)
        d = _error(model, b)
        e = huber ** 2 * (torch.sqrt(1 + (d / huber) ** 2) - 1) if huber else d ** 2
        loss = (e.mean(-1) * mask).sum() / count
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        run = loss.item() if it == 0 else .98 * run + .02 * loss.item()
        if (it + 1) % every == 0 or it == steps - 1:
            mse = float((d.detach().square().mean(-1) * mask).sum() / count)
            hist.append(dict(step=it + 1, loss=run, mse=mse, grad=float(gn), sec=round(time.time() - t0, 1)))
            if log:
                log(f'    train {it + 1}/{steps} loss {run:.5f} mse {mse:.5f} grad {float(gn):.2f} '
                    f'{time.time() - t0:.0f}s')
        del b, d, e, loss
    model.eval()
    return hist


@torch.no_grad()
def holdout_mse(model, data, B=416, L=24, burn=8, batches=8, seed=123):
    """Pre-update diagnostic on the replay mixture, as in Stage 1."""
    gen = torch.Generator(device=data.dev).manual_seed(seed)
    tot = cnt = 0.
    for _ in range(batches):
        b, mask = data.batch(B, L, burn, gen)
        tot += float((_error(model, b).square().mean(-1) * mask).sum())
        cnt += float(mask.sum())
    if not cnt:
        raise ValueError('no live action labels for MSE')
    return tot / cnt


@torch.no_grad()
def self_check():
    """CPU only. Synthetic rows + measured clocks, no policy weights or optimizer."""
    from tempfile import TemporaryDirectory
    from l4_common import attach, plain
    from observer import replay_window

    class Probe:
        # Expose independent depth, RGB, seed and frame values instead of pixels.
        points = 2

        def timed(self, e, seed):
            f = e['frame'].float()
            key = torch.as_tensor(seed).reshape(-1, *([1] * (f.ndim - 1))).expand_as(f).float()
            def values(tag):
                g, o = e['geo_' + tag], e['obj_' + tag]
                return torch.stack((g[..., 0, 0], g[..., 53, 1], o[..., 0], o[..., 1], f, key), -1)
            return dict(cloud=torch.stack((values('d'), values('rgb')), -2))

    probe = Probe()
    data = Data(probe, device='cpu', cache_mib=1)
    with TemporaryDirectory() as folder:
        refs = []
        for j, (profile, n, nw) in enumerate([('normal', 60, 0), ('busy', 53, 16), ('load', 6, 2)]):
            p = Path(folder) / str(j)
            p.mkdir()
            job = attach(dict(id=j, max_steps=n - nw + 3, snapdata=(None, [None] * nw)),
                         profile, seed=110 + j)
            (p / 'jobs.json').write_text(json.dumps(plain([job])))
            k = np.arange(n, dtype=np.int32) - nw
            t = np.arange(n, dtype=np.float32) + data.n
            geo = np.zeros((n, 54, 12), np.float32)
            geo[..., 3:] = np.eye(3).ravel()
            geo[..., 0] = t[:, None]
            geo[..., 1] = t[:, None] * 2
            obj = np.zeros((n, 7), np.float32)
            obj[:, 0], obj[:, 1], obj[:, 6] = -t, t * 3, 1
            f = p / 'shard.00.npz'
            np.savez(f, job=np.full(n, j), k=k, warm=k < 0, geo=geo, obj=obj,
                     obs=np.tile(t[:, None], (1, 817)), goal=np.tile(t[:, None], (1, 7)),
                     a_t=np.tile(t[:, None], (1, 52)))
            data.add_files([f], j)
            ref = replay_window(probe, None, 'L4', torch.from_numpy(geo)[None],
                                torch.from_numpy(obj)[None], [0], [0], n,
                                [sensor_seed(job)], [clock_for(job)])['cloud'][0]
            refs.append(ref)
        full = torch.cat(refs)
        starts = [0, 23, 25, 58, 60, 81, 113]
        b, mask = data.gather(starts, 24)
        for i, (s, end) in enumerate(zip(starts, [60, 60, 60, 60, 113, 113, 119])):
            idx = torch.arange(s, s + 24).clamp_max(end - 1)
            torch.testing.assert_close(b['cloud'][i], full[idx], atol=1e-5, rtol=0.)
            for field in ('x', 'goal', 'a_t'):
                assert torch.equal(b[field][i, :, 0], idx.float())
        assert mask.sum(1).tolist() == [24, 16, 16, 0, 8, 16, 4]
        assert data.rendered == data.cached < mask.numel()
        before = data.rendered
        b2, _ = data.gather(starts, 24)
        assert torch.equal(b2['cloud'], b['cloud']) and data.rendered == before
        # Compare random window and mask draws against Stage 1's tensor path on CPU.
        oracle = Stage1Data(device='cpu', store=torch.device('cpu'))
        oracle.n, oracle.ss, oracle.se, oracle.t = data.n, data.ss, data.se, data.t
        args = (32, 24, 8)
        got, mask = data.batch(*args, torch.Generator().manual_seed(7))
        expected, expected_mask = oracle.batch(*args, torch.Generator().manual_seed(7))
        assert torch.equal(mask, expected_mask)
        assert all(torch.equal(got[k], expected[k]) for k in ('x', 'goal', 'a_t'))
        torch.testing.assert_close(got['cloud'], full[got['x'][..., 0].long()], atol=1e-5, rtol=0.)
        return dict(ok=True, rows=data.n, unique_rendered=data.rendered, cache_hits=data.hits,
                    cached=data.cached, random_windows=args[0])


if __name__ == '__main__':
    torch.set_num_threads(1)
    print(json.dumps(self_check()))
