"""Milliseconds of one captured policy gradient (the actor part of an iteration), original and fused, on the same starting states.
usage: source env.sh; guard.sh ... py time_actor.py [REPEATS]"""

import faulthandler
import os
import signal
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_fused import report
from offline import Offline, run_checkpoint
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.imagination import FusedImagination
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.online_engine import _PolicyGradientGraph


def milliseconds(call, repeats):
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        call()
        torch.cuda.synchronize()
        times.append(1e3 * (time.perf_counter() - start))
    return sorted(times)[len(times) // 2]


if __name__ == "__main__":
    faulthandler.register(signal.SIGUSR1)  # kill -USR1: where is the compiler
    repeats = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    batch, horizon = int(os.environ.get("BATCH", 1024)), int(os.environ.get("H", 32))
    setup = Offline(run_checkpoint(), batch=batch, horizon=horizon)
    groups = [setup.starts(k * batch) for k in range(3)]
    print("observation differences", [e for _, e in groups])
    graphs = {}
    for name, compute in (("original", setup.engine._actor_gradient), ("fused", FusedImagination(setup.engine).actor_gradient)):
        if name not in os.environ.get("VERSIONS", "original,fused").split(","):
            continue
        t = time.time()
        torch.cuda.reset_peak_memory_stats()
        graphs[name] = _PolicyGradientGraph(setup.engine, compute, uses_reward=True)
        graphs[name](groups[0][0])
        torch.cuda.synchronize()
        built = time.time() - t
        ms = [milliseconds(lambda: graphs[name](groups[k % 3][0]), repeats) for k in range(3)]
        print(f"{name}: {batch} x {horizon}, median {ms} ms, build {built:.0f} s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    if len(graphs) == 2:
        for args, _ in groups:
            copies = []
            for name in graphs:
                stats, grads, data = graphs[name](args)
                copies.append((dict((k, v.clone()) for k, v in stats.items()), [g.clone() for g in grads], [d.clone() for d in data]))
            report("fused against original", copies[1], copies[0])
