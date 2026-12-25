"""DEXGYM_REPLAY_THREADS: the same world-model batches and sampler state as the plain reads, and the time per batch.
usage: source env.sh; [ENVS=12288] [ROWS=150] py check_replay.py [THREADS ...]      processor only"""

import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_replay import OnlineReplay


def filled(rows, envs):
    replay = OnlineReplay(rows, envs, "cpu", seed=5, graded_penetration=True, perception_width=200, domain=True)
    noise = torch.Generator().manual_seed(1)
    for name, tensor in replay._storage.items():
        if tensor.dtype == torch.float32:
            tensor[:] = torch.randn(tensor.shape[1:], generator=noise)
            tensor += torch.arange(rows).view(-1, *[1] * (tensor.ndim - 1))
    store = replay._storage
    ended = torch.rand(rows, envs, generator=noise) < .03
    store["valid"][:] = torch.rand(rows, envs, generator=noise) > .02
    store["imagination_valid"][:] = store["valid"]
    for name in ("terminated", "truncated", "safety_failure"):
        store[name][:] = ended & (torch.rand(rows, envs, generator=noise) < .5)
    store["done"][:] = ended
    store["episode_id"][:] = ended.long().cumsum(0) - ended.long()
    store["reference_cursor"][:] = torch.arange(rows)[:, None]
    store["next_reference_cursor"][:] = torch.arange(rows)[:, None] + 1
    replay.steps_added = rows + 37  # the ring has wrapped round
    replay._valid_transitions = replay._imagination_starts = int(store["valid"].sum())
    return replay


if __name__ == "__main__":
    torch.set_num_threads(1)  # as in training
    replay = filled(int(os.environ.get("ROWS", 150)), int(os.environ.get("ENVS", 12288)))
    state = replay.generator.get_state()
    reference = None
    for threads in (0, *map(int, sys.argv[1:] or ("2", "4", "6"))):
        replay._readers = ThreadPoolExecutor(threads) if threads else None
        replay.generator.set_state(state)
        replay.sampled_wm_positions = 0
        batches, times = [], []
        for _ in range(30):
            start = time.perf_counter()
            batches.append(replay.sample(2048, 8))
            times.append(1e3 * (time.perf_counter() - start))
        end = replay.generator.get_state(), replay.sampled_wm_positions
        if reference is None:
            reference = batches, end
        same = (all(a.keys() == b.keys() and all(torch.equal(a[k], b[k]) and a[k].dtype == b[k].dtype for k in a) for a, b in zip(batches, reference[0]))
                and torch.equal(end[0], reference[1][0]) and end[1] == reference[1][1])
        print(f"{threads} threads: {sorted(times)[15]:.1f} ms per batch, identical {same}, mask share {float(batches[0]['mask'].float().mean()):.2f}", flush=True)
