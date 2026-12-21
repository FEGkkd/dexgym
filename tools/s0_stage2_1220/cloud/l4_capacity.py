"""CUDA L4 replay and backward benchmark. No optimizer, rollout or file writes.

Every pass draws the same windows. The first populates the host cloud cache
and warms CUDA. Timed repeats use cached exposures. The offline fixture has
no teacher labels, so zero targets exercise the MSE graph only.
"""
import argparse
import json
import time

import numpy as np
import torch

from l4_common import HERE, load_r8, mix
from l4_train import Data, _error, _segment_index
from projector import D435


class Nominal(Data):
    """Give independent camera clocks a shared, read-only trajectory."""
    def __init__(self, batch, window):
        sensor = D435().cuda().eval()
        # One cached FP32 payload per distinct exposure in this batch at most.
        super().__init__(sensor, cache_mib=batch * window * sensor.points * 6 * 4 / 2**20)
        with np.load(HERE / 'checks/nominal.npz', allow_pickle=False) as z:
            self.t = {k: torch.from_numpy(z[k]).float() for k in ('x', 'goal', 'geo', 'obj')}
        n = self.period = len(self.t['x'])
        if window > n or any(len(v) != n for v in self.t.values()):
            raise ValueError('window exceeds fixture or misaligned rows')
        self.t['a_t'] = torch.zeros(n, 52)
        self.t['warm'] = torch.zeros(n, dtype=torch.bool)
        # Approximate R0's 200k controls for full batches. Only indexes scale
        # with job count. Data.batch retains its 15% segment-start sampling.
        jobs = mix([dict(id=i, max_steps=n) for i in range(min(212, max(3, batch)))],
                   1000, 0, stream=8)
        k = np.arange(n)
        parts, frames = [], 0
        for i, job in enumerate(jobs):
            part = _segment_index(job, k, k < 0, i * n, frames)
            parts.append(part)
            frames += len(part['frame'])
        self.index = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
        self.slot = np.full(frames, -1, np.int64)
        self.n = n * len(jobs)
        self.starts = np.repeat(np.arange(len(jobs)) * n, n)
        self.ends = self.starts + n

    def _rows(self, fields, idx):
        return super()._rows(fields, idx % self.period)


def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def run_pass(model, data, batch, window, burn):
    gen = torch.Generator(device='cuda').manual_seed(1000)
    rendered, hits = data.rendered, data.hits
    torch.cuda.reset_peak_memory_stats()
    start = stamp()
    b, mask = data.batch(batch, window, burn, gen)
    ready = stamp()
    try:
        count = mask.sum()
        d = _error(model, b)
        e = d ** 2
        loss = (e.mean(-1) * mask).sum() / count
        forward = stamp()
        loss.backward()
        backward = stamp()
        # Same finite norm check and clipping as L4. Only .grad is touched.
        if any(p.grad is None for p in model.parameters() if p.requires_grad):
            raise RuntimeError('missing gradient')
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss) or not count:
            raise RuntimeError('invalid masked loss')
    finally:
        model.zero_grad(set_to_none=True)
    end = stamp()
    if any(p.grad is not None for p in model.parameters()):
        raise RuntimeError('gradient cleanup failed')
    return dict(gather_ms=1000*(ready-start), forward_ms=1000*(forward-ready),
                backward_ms=1000*(backward-forward), check_clear_ms=1000*(end-backward),
                total_ms=1000*(end-start), peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30,
                peak_reserved_GiB=torch.cuda.max_memory_reserved()/2**30,
                rendered=data.rendered-rendered, hits=data.hits-hits,
                masked_frames=int(count), grad_norm=float(norm))


def measure(batch, window, burn, repeats):
    if min(batch, window, repeats) < 1 or not 0 <= burn < window:
        raise ValueError('require positive batch/window/repeats and 0 <= burn < window')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(1000)
    model, original = load_r8('cuda')
    data = Nominal(batch, window)
    # Training mode selects checkpointed voxelization and cuDNN GRU backward.
    # Neither this model nor the camera has running statistics to update.
    model.train()
    param_bytes = sum(p.numel()*p.element_size() for p in model.parameters() if p.requires_grad)
    torch.cuda.empty_cache()
    cold = run_pass(model, data, batch, window, burn)
    rows = [run_pass(model, data, batch, window, burn) for _ in range(repeats)]
    model.eval()
    if any(not torch.equal(value, original['state'][key]) for key, value in model.state_dict().items()):
        raise RuntimeError('R8 state changed')
    if any(r['rendered'] or r['hits'] != cold['rendered'] for r in rows):
        raise RuntimeError('replay cache mismatch')
    free, total = torch.cuda.mem_get_info()
    # Approximate free memory outside the peak reservation using end-of-run
    # non-PyTorch usage. AdamW step temporaries and future co-tenants are unknown.
    reserved_peak = max(r['peak_reserved_GiB'] for r in [cold, *rows])
    moments = 2 * param_bytes
    headroom = (free + torch.cuda.memory_reserved() - moments) / 2**30 - reserved_peak
    sec = sum(r['total_ms'] for r in rows) / 1000
    fb_sec = sum(r['forward_ms'] + r['backward_ms'] for r in rows) / 1000
    return dict(device=torch.cuda.get_device_name(), total_GiB=total/2**30, free_end_GiB=free/2**30,
                batch=batch, window=window, burn=burn, repeats=repeats, visual_chunk=model.CHUNK,
                targets='synthetic zeros', includes_physics=False, optimizer_steps=0,
                state_unchanged=True, gradients_finite=True, gradients_cleared=True,
                cold_warmup=cold, cached=rows, cached_batches_s=repeats/sec,
                cached_frames_s=batch*window*repeats/sec, forward_backward_frames_s=batch*window*repeats/fb_sec,
                peak_allocated_GiB=max(r['peak_allocated_GiB'] for r in [cold, *rows]),
                peak_reserved_GiB=reserved_peak, adamw_moments_est_MiB=moments/2**20,
                headroom_after_moments_est_GiB=headroom, includes_optimizer_temporaries=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument('--batch', '-B', type=int, default=416)
    p.add_argument('--window', '-L', type=int, default=24)
    p.add_argument('--burn', type=int, default=8)
    p.add_argument('--repeats', type=int, default=3)
    print(json.dumps(measure(**vars(p.parse_args())), allow_nan=False))
