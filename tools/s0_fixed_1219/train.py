"""GPU-resident DAgger dataset (all rounds, all frames kept, no reweighting) and the action-MSE trainer."""
import glob
import json
import time
from pathlib import Path

import numpy as np
import torch

from model import KEEP

HERE = Path(__file__).resolve().parent


class Data:
    FIELDS = ('x', 'geo', 'obj', 'goal', 'a_t')

    def __init__(self, device='cuda', store=None, trunc=None):
        """store='cpu': frames stay in host memory (GPU-sampled rounds outgrow the card); each batch is gathered on
        the CPU, pinned and copied (~14 ms for 416 x 24 with 4 threads). Indices/segments live with the frames."""
        self.dev = device
        self.store = store or device
        # trunc=(deg, mm): loss weight 0 for frames a segment would not have had under truncation at deg/mm held for
        # 10 controls (older rounds were collected with 35 deg / 25 mm). The frames stay in the buffer (GRU input).
        self.trunc = trunc
        self.masked = {}
        self.parts = {k: [] for k in self.FIELDS + ('warm',)}
        self.seg_start, self.seg_end = [], []
        self.n = 0
        self.files = []
        self.per_round = {}

    def add_files(self, files, tag):
        cnt = 0
        for f in sorted(files):
            z = np.load(f)
            n = len(z['k'])
            if n == 0:
                continue
            x = torch.from_numpy(np.ascontiguousarray(z['obs'][:, KEEP])).to(self.store)
            self.parts['x'].append(x)
            self.parts['geo'].append(torch.from_numpy(z['geo']).to(self.store))
            self.parts['obj'].append(torch.from_numpy(z['obj']).to(self.store))
            self.parts['goal'].append(torch.from_numpy(z['goal']).to(self.store))
            self.parts['a_t'].append(torch.from_numpy(z['a_t']).to(self.store))
            warm = z['warm'] if 'warm' in z.files else np.zeros(n, bool)
            if self.trunc is not None:
                drop = truncated_after(z['job'], warm, z['rot_err'], z['pos_err'], *self.trunc)
                self.masked[tag] = [self.masked.get(tag, [0, 0])[0] + int(drop.sum()),
                                    self.masked.get(tag, [0, 0])[1] + int((~warm).sum())]
                warm = warm | drop
            self.parts['warm'].append(torch.from_numpy(warm).to(self.store))
            job = z['job']
            new = np.r_[True, job[1:] != job[:-1]]  # one job = one segment (warm rows first)
            sid = np.cumsum(new) - 1
            starts = np.flatnonzero(new)
            ends = np.r_[starts[1:], n]
            self.seg_start.append(torch.from_numpy(starts[sid] + self.n).to(self.store))
            self.seg_end.append(torch.from_numpy(ends[sid] + self.n).to(self.store))
            self.n += n
            cnt += n
            self.files.append(str(f))
        self.per_round[tag] = self.per_round.get(tag, 0) + cnt
        self.live = int((~torch.cat(self.parts['warm'])).sum()) if self.parts['warm'] else 0
        self._cat()
        return cnt

    def _cat(self):
        self.t = {k: torch.cat(v) for k, v in self.parts.items()}
        self.parts = {k: [v] for k, v in self.t.items()}
        self.ss = torch.cat(self.seg_start)
        self.se = torch.cat(self.seg_end)
        self.seg_start, self.seg_end = [self.ss], [self.se]

    @property
    def gpu_gb(self):
        if self.store == 'cpu':
            return 0.
        return sum(v.numel() * v.element_size() for v in self.t.values()) / 2 ** 30

    @property
    def host_gb(self):
        if self.store != 'cpu':
            return 0.
        return sum(v.numel() * v.element_size() for v in self.t.values()) / 2 ** 30

    def batch(self, B, L, burn, gen):
        if self.store == 'cpu':
            return self._batch_host(B, L, burn, gen)
        i = torch.randint(self.n, (B,), device=self.dev, generator=gen)
        ss, se = self.ss[i], self.se[i]
        at_start = torch.rand(B, device=self.dev, generator=gen) < .15
        i = torch.where(at_start, ss, i)
        s = torch.minimum(i, torch.maximum(ss, se - L))
        t = torch.arange(L, device=self.dev)
        idx = s[:, None] + t
        valid = idx < se[:, None]
        idx = torch.minimum(idx, se[:, None] - 1)
        b = {k: v[idx] for k, v in self.t.items()}
        # loss: live frames only (warm-up history rows never), after `burn` frames unless the window opens the segment
        mask = valid & ~b.pop('warm') & ((t >= burn)[None] | (s == ss)[:, None])
        return b, mask


    def _batch_host(self, B, L, burn, gen):
        # same sampling rule as the GPU path; the random draws come from the (CUDA) generator, then move to the host
        i = torch.randint(self.n, (B,), device=gen.device, generator=gen).cpu()
        at_start = (torch.rand(B, device=gen.device, generator=gen) < .15).cpu()
        ss, se = self.ss[i], self.se[i]
        i = torch.where(at_start, ss, i)
        s = torch.minimum(i, torch.maximum(ss, se - L))
        t = torch.arange(L)
        idx = s[:, None] + t
        valid = idx < se[:, None]
        idx = torch.minimum(idx, se[:, None] - 1)
        threads = torch.get_num_threads()
        torch.set_num_threads(4)
        try:
            b = {k: v[idx].pin_memory().to(self.dev, non_blocking=True) for k, v in self.t.items()}
        finally:
            torch.set_num_threads(threads)
        mask = valid.to(self.dev) & ~b.pop('warm') & ((t >= burn)[None] | (s == ss)[:, None]).to(self.dev)
        return b, mask


def truncated_after(job, warm, rot, pos, deg, mm, run=10):
    """Live frames after the control at which `run` consecutive controls beyond deg / mm would have truncated the
    segment (that control itself is kept, as the collector records it)."""
    drop = np.zeros(len(job), bool)
    bounds = np.flatnonzero(np.r_[True, job[1:] != job[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = np.arange(a, b)[~warm[a:b]]
        bad = (rot[idx] > deg) | (pos[idx] > mm)
        c = 0
        for i, x in enumerate(bad):
            c = c + 1 if x else 0
            if c >= run:
                drop[idx[i + 1:]] = True
                break
    return drop


def make_opt(model, lr, teacher_scale):
    return torch.optim.AdamW([dict(params=model.new_params(), lr=lr, weight_decay=1e-4, base=lr),
                              dict(params=model.teacher_params(), lr=lr * teacher_scale, weight_decay=0.,
                                   base=lr * teacher_scale)], betas=(.9, .99))


def train(model, opt, data, steps, B=256, L=32, burn=8, warmup=200, seed=0, log=None, every=250, huber=None):
    gen = torch.Generator(device=data.dev)
    gen.manual_seed(seed)
    model.train()
    hist = []
    t0 = time.time()
    run = 0.
    for it in range(steps):
        f = min(1., (it + 1) / warmup) * (.5 * (1 + np.cos(np.pi * it / steps)) * .9 + .1)
        for g in opt.param_groups:
            g['lr'] = g['base'] * f
        b, mask = data.batch(B, L, burn, gen)
        a, _ = model(b['x'], b['geo'], b['obj'], b['goal'], aug=True, gen=gen)
        d = a - b['a_t']
        if huber:
            e = huber ** 2 * (torch.sqrt(1 + (d / huber) ** 2) - 1)
        else:
            e = d ** 2
        loss = (e.mean(-1) * mask).sum() / mask.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run = loss.item() if it == 0 else .98 * run + .02 * loss.item()
        if (it + 1) % every == 0 or it == steps - 1:
            with torch.no_grad():
                mse = ((d ** 2).mean(-1) * mask).sum() / mask.sum()
            hist.append(dict(step=it + 1, loss=run, mse=float(mse), grad=float(gn), sec=round(time.time() - t0, 1)))
            if log:
                log(f'    train {it + 1}/{steps} loss {run:.5f} mse {float(mse):.5f} grad {float(gn):.2f} '
                    f'{time.time() - t0:.0f}s')
    model.eval()
    return hist


@torch.no_grad()
def holdout_mse(model, data, B=256, L=32, burn=8, batches=8, seed=123):
    gen = torch.Generator(device=data.dev)
    gen.manual_seed(seed)
    tot = cnt = 0.
    for _ in range(batches):
        b, mask = data.batch(B, L, burn, gen)
        a, _ = model(b['x'], b['geo'], b['obj'], b['goal'])
        tot += float((((a - b['a_t']) ** 2).mean(-1) * mask).sum())
        cnt += float(mask.sum())
    return tot / cnt
