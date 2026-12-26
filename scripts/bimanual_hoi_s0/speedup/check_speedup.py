"""Do the compiled collection and the compiled policy update (DEXGYM_FUSED_STEP=1 DEXGYM_FUSED_IMAGINATION=1) compute the same as the
original with the settings of a real run?  Starts like the training, compares both on live states, trains nothing and ends.
Taken over from the take6 thread (2026-12-26).
usage (training machine): ENTRY=scripts/bimanual_hoi_s0/speedup/check_speedup.py DEXGYM_FUSED_STEP=1 DEXGYM_FUSED_IMAGINATION=1 [WARM=...] train.sh NAME END ...
Prints PARITY (largest difference of every part of a control step), INTERVAL (physics, against the original's own repeat) and POLICY
(relative difference of loss and gradients; "original again" is the same function with FP32 instead of TF32 products, for scale)."""

import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from profile_collect import compare_intervals

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import v1g_train
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.imagination import FusedImagination


def relative(a, b):
    return float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))


def report(label, result, reference):
    (stats, grads, data), (stats0, grads0, data0) = result, reference
    flat = lambda gs: torch.cat([g.flatten() for g in gs])
    print(f"POLICY {label}: loss {relative(stats['actor_loss'], stats0['actor_loss']):.1e} gradient {relative(flat(grads), flat(grads0)):.1e} "
          f"worst tensor {max(relative(a, b) for a, b in zip(grads, grads0, strict=True)):.1e} features {relative(data[0], data0[0]):.1e} "
          f"targets {relative(data[1], data0[1]):.1e} alive differs {int((data[2] != data0[2]).sum())} of {data0[2].numel()} "
          f"survival {float(stats['imagined_survival']):.4f} {float(stats0['imagined_survival']):.4f} finite {bool(torch.isfinite(flat(grads)).all())}", flush=True)


def keep(result):
    stats, grads, data = result
    return {k: v.clone() for k, v in stats.items()}, [g.clone() for g in grads], [d.clone() for d in data]


def check(args, engine, *_, **__):
    engine.iteration += 1
    for _ in range(int(os.environ.get("WARM_STEPS", 20))):
        engine.collect(2)
    physical = engine.task.physical
    print("GAP", float(physical.domain.gap), "iteration", engine.iteration, "switches",
          {k: os.environ[k] for k in ("DEXGYM_FINGER_PADS", "DEXGYM_FINGER_SLIP", "DEXGYM_HAND_REACH", "DEXGYM_HAND_REACH_INDEX", "DEXGYM_FINGER_ROOM", "DEXGYM_SKIN_DRAW") if k in os.environ})
    captured, physical.batch.capture_physics = physical.batch.capture_physics, False  # the original substeps without a graph of their own: two graphs do not fit the arena
    compare_intervals(physical.batch)
    physical.batch.capture_physics = captured
    parts = {name: getattr(physical.fused, name) for name in physical.fused.names}
    for part in parts.values():
        part.checks = {}
    for _ in range(25):
        engine.collect(2)
    for name, part in parts.items():
        print("PARITY", name, "versions", len(part.versions), "largest differences", [f"{part.checks[i]:.1e}" for i in sorted(part.checks)], flush=True)
        part.checks = None
    original, fused = engine._actor_gradient, FusedImagination(engine).actor_gradient
    for _ in range(3):
        starts = engine.buffer.sample_starts(engine.cfg.pi_batch)
        run = lambda function: keep(_run(engine, function, starts))
        reference = run(original)
        torch.set_float32_matmul_precision("highest")
        again = run(original)
        torch.set_float32_matmul_precision("high")
        report("original again", again, reference)
        report("compiled", run(fused), reference)
    print("CHECK DONE", flush=True)
    os._exit(0)


def _run(engine, function, starts):
    graph, engine.actor_gradient_graph = engine.actor_gradient_graph, None
    try:
        engine._actor_gradient = function
        return engine._policy_gradient(starts=starts)
    finally:
        engine.actor_gradient_graph = graph
        del engine._actor_gradient


if __name__ == "__main__":
    v1g_train.run_iterations = check
    v1g_train.main()
