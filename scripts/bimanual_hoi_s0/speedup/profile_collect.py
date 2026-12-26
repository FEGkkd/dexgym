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


def compare_intervals(batch):
    """The same start state and command through the original substep loop twice and through the single graph: rounding only?"""
    import warp as wp

    from dexgym.tasks.direct.bimanual_hoi_s0.mdp import Command

    data = batch.data
    fields = [wp.to_torch(getattr(data, name)) for name in ("qpos", "qvel", "ctrl", "qacc_warmstart", "time", "act") if getattr(data, name).size]
    fields.append(batch._previous_wrist)
    with batch.stream():
        saved = [f.clone() for f in fields]
        command = Command(batch.ctrl[:, batch._actuator_ids].clone(), batch._previous_wrist.clone())
        command.wrist_pose[..., 0] += .003
        graph, results = batch.interval, []
        for interval in (None, None, graph):
            for f, value in zip(fields, saved, strict=True):
                f.copy_(value)
            batch.interval = interval
            contact = type(batch).step(batch, command)
            results.append([batch.qpos.clone(), batch.qvel.clone(), *(getattr(contact, n).float().clone() for n in contact.__dataclass_fields__)])
        for f, value in zip(fields, saved, strict=True):
            f.copy_(value)
        batch.mjw.kinematics(batch._model, data)
        names = ["qpos", "qvel", *contact.__dataclass_fields__]
        for label, a in (("original again", results[1]), ("one graph", results[2])):
            print("INTERVAL", label, {n: f"mean {float((x - y).abs().mean()):.1e} max {float((x - y).abs().max()):.1e}" for n, x, y in zip(names, a, results[0], strict=True)})


def profile(args, engine, *_, **__):
    warm = int(os.environ.get("WARM", 6))
    steps = int(os.environ.get("STEPS", 10))
    engine.iteration = 3000
    for _ in range(warm):
        engine.collect(2)
    physical = engine.env.physical_env

    if physical.batch.interval is not None:
        compare_intervals(physical.batch)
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
    import warp as wp

    used = []
    for _ in range(12):  # how much of the simulator's buffers the training really fills
        engine.collect(1)
        rows, total = wp.to_torch(batch.data.nefc), int(wp.to_torch(batch.data.nacon)[0])
        used.append((int(rows.max()), float(rows.float().mean()), total / physical.num_envs, int(wp.to_torch(batch.data.ncollision)[0]) / physical.num_envs))
    print("BUFFERS constraints per world: limit", batch.constraints_per_world, "largest", max(u[0] for u in used), "mean", round(used[-1][1], 1),
          "| contacts per world: limit", batch.contacts_per_world, "mean over worlds, largest", round(max(u[2] for u in used), 1),
          "| pairs after the broad phase per world", round(max(u[3] for u in used), 1), "| overflow", int((batch._overflow != 0).sum()), flush=True)
    opt = batch._model.opt
    print("SOLVER", {k: (v.numpy().ravel()[:1].tolist() if hasattr(v, "numpy") else str(v)) for k in ("iterations", "ls_iterations", "ccd_iterations", "tolerance", "ls_tolerance", "ccd_tolerance", "cone", "solver", "jacobian", "integrator", "is_sparse")
                     if (v := getattr(opt, k, getattr(batch._model, k, None))) is not None}, flush=True)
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
