"""Where the time of one collection step goes: wall milliseconds of each part with the card synchronized before and after it,
then the same step without synchronizing, and how many kernels each part starts.
usage: ENVS=8192 ENTRY=scripts/bimanual_hoi_s0/speedup/profile_collect.py train_local.sh NAME 100000"""

import os
import sys
import time
from collections import defaultdict

import torch

from dexgym.tasks.direct.bimanual_hoi_s0 import env as env_module
from dexgym.tasks.direct.bimanual_hoi_s0 import sim_batch
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import v1g_train

spent, calls, stack, enabled = defaultdict(float), defaultdict(int), [], [False]


def timed(owner, name, label):
    original = getattr(owner, name)

    def wrapper(*args, **kwargs):
        if not enabled[0]:
            return original(*args, **kwargs)
        torch.cuda.synchronize()
        start = time.perf_counter()
        stack.append(0.)
        result = original(*args, **kwargs)
        torch.cuda.synchronize()
        total = time.perf_counter() - start
        inner = stack.pop()
        spent[label] += total - inner
        calls[label] += 1
        if stack:
            stack[-1] += total
        return result

    setattr(owner, name, wrapper)


def profile(args, engine, *_, **__):
    warm = int(os.environ.get("WARM", 6))
    steps = int(os.environ.get("STEPS", 10))
    engine.iteration = 3000
    for _ in range(warm):
        engine.collect(2)
    physical = engine.env.physical_env

    if physical.fused is not None:
        parts = {name: getattr(physical.fused, name) for name in physical.fused.names}
        for part in parts.values():
            part.checks = {}
        engine.collect(4)
        for name, part in parts.items():
            print("PARITY", name, "versions", len(part.versions), "largest differences", [f"{part.checks[i]:.1e}" for i in sorted(part.checks)])
            part.checks = None

    def plain(n):
        torch.cuda.synchronize()
        start = time.perf_counter()
        engine.collect(n)
        torch.cuda.synchronize()
        return 1e3 * (time.perf_counter() - start) / n

    print("PLAIN ms per control step", [round(plain(steps), 1) for _ in range(3)], "envs", physical.num_envs, flush=True)
    batch = physical.batch
    timed(engine, "collect", "collect: actor, statistics")
    timed(engine.task, "read", "read state")
    timed(engine.buffer, "add", "replay add")
    timed(engine.env, "step", "env wrapper")
    timed(physical, "step", "physical step: rest")
    timed(batch, "step", "batch step: rest")
    timed(batch, "_solve", "solver")
    timed(batch, "_contacts", "contacts")
    if hasattr(batch, "contact_reduction"):
        timed(batch, "contact_reduction", "contacts")
    timed(batch, "state", "batch state")
    timed(physical, "_observation", "observation")
    if physical.fused is not None:
        for name in physical.fused.names:
            timed(physical.fused, name, "fused " + name)
    timed(batch, "reset", "reset: simulator state")
    timed(physical.perception, "reset", "reset: sensing model")
    timed(physical, "_rigid_excursion", "reset: rigid excursion")
    timed(physical, "_sample_execution", "reset: execution errors")
    if physical.domain is not None:
        timed(physical.domain, "reset", "reset: physics parameters")
    timed(physical, "_executed", "delays, arm calibration")
    timed(physical, "_reset", "reset")
    if physical.fused is None:  # inside the compiled parts nothing can be timed separately
        timed(physical, "_goal", "goal")
        timed(physical, "contact_guidance", "contact guidance")
        timed(env_module, "reward", "reward")
        timed(env_module, "decode_action", "decode")
        timed(env_module, "advance", "advance")
        for name in ("perceive", "advance", "hand_command", "sent_wrist"):
            timed(physical.perception, name, "perception." + name)
    for name in ("_kick_object", "_push_object", "_slip_object"):
        timed(physical, name, "kicks, pushes")
    if physical.reset_sampler is not None:
        timed(physical.reset_sampler, "observe", "reset sampler")
    enabled[0] = True
    engine.collect(steps)
    enabled[0] = False
    total = sum(spent.values())
    print(f"SYNCHRONIZED {1e3 * total / steps:.1f} ms per control step")
    for label, seconds in sorted(spent.items(), key=lambda item: -item[1]):
        print(f"PART {label:32s} {1e3 * seconds / steps:7.2f} ms  {100 * seconds / total:5.1f} %  {calls[label] / steps:.0f} calls")
    from torch.profiler import ProfilerActivity, profile as recorder

    with recorder(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as record:
        engine.collect(2)
    events = [e for e in record.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    busy = sum(e.device_time for e in events) / 2e3
    print(f"KERNELS {len(events) / 2:.0f} per control step, {busy:.1f} ms of kernel time")
    by_name = defaultdict(lambda: [0, 0.])
    for e in events:
        by_name[e.name][0] += 1
        by_name[e.name][1] += e.device_time / 2e3
    for name, (count, ms) in sorted(by_name.items(), key=lambda item: -item[1][1])[:45]:
        print(f"KERNEL {ms:7.2f} ms {count / 2:7.0f} x {name[:110]}")
    print("MEMORY used GB", round((torch.cuda.mem_get_info()[1] - torch.cuda.mem_get_info()[0]) / 2**30, 1), flush=True)
    os._exit(0)


if __name__ == "__main__":
    v1g_train.run_iterations = profile
    v1g_train.main()
