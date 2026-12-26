"""Is the fused imagination the same function as the original? Compares both, and each with double precision where asked (--fp64).
usage: source env.sh; [DEVICE=cpu] py check_fused.py [BACKEND=inductor|aot_eager|eager]"""

import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from offline import Offline, run_checkpoint
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.imagination import FusedImagination


def relative(a, b):
    a, b = a.double(), b.double()
    return float((a - b).norm() / b.norm().clamp_min(1e-30))


def report(name, result, reference):
    stats, grads, data = result
    stats0, grads0, data0 = reference
    whole = relative(torch.cat([g.flatten() for g in grads]), torch.cat([g.flatten() for g in grads0]))
    print(f"{name}: loss {relative(stats['actor_loss'], stats0['actor_loss']):.2e} gradient {whole:.2e} worst tensor "
          f"{max(relative(a, b) for a, b in zip(grads, grads0)):.2e} features {relative(data[0], data0[0]):.2e} "
          f"targets {relative(data[1], data0[1]):.2e} alive differs {int((data[2] != data0[2]).sum())} "
          f"action gradients {[round(relative(stats[k], stats0[k]), 7) for k in ('left_finger_gradient_norm', 'right_finger_gradient_norm', 'wrist_action_gradient_norm')]}", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    setup = Offline(run_checkpoint(), device=os.environ.get("DEVICE", "cpu"), batch=int(os.environ.get("BATCH", 32)), horizon=int(os.environ.get("H", 4)))
    fused = FusedImagination(setup.engine, backend=sys.argv[1] if len(sys.argv) > 1 else "inductor")
    for k in range(int(os.environ.get("GROUPS_", 2))):
        args, _ = setup.starts(k * setup.batch)
        t = time.time()
        plain = setup.engine._actor_gradient(*args)
        middle = time.time()
        result = fused.actor_gradient(*args)
        print(f"group {k}: plain {middle - t:.2f} s, fused {time.time() - middle:.2f} s")
        report("fused against plain", result, plain)
