"""Is the difference between the fused and the original policy gradient only rounding?
Training multiplies matrices in TF32 (10-bit mantissa). The original in full FP32 is the reference; the fused version may be as far from it
as the original in TF32 is, and in FP32 the two must agree much more closely.
usage: source env.sh; guard.sh ... py check_rounding.py [GROUPS]"""

import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_fused import report
from offline import Offline, run_checkpoint
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.imagination import FusedImagination


def copy(result):
    stats, grads, data = result
    return {k: v.clone() for k, v in stats.items()}, [g.clone() for g in grads], [d.clone() for d in data]


if __name__ == "__main__":
    setup = Offline(run_checkpoint(), batch=int(os.environ.get("BATCH", 1024)), horizon=int(os.environ.get("H", 32)))
    versions = {"original": setup.engine._actor_gradient, "fused": FusedImagination(setup.engine).actor_gradient}
    groups = [setup.starts(k * setup.batch)[0] for k in range(int(sys.argv[1]) if len(sys.argv) > 1 else 3)]
    results = {}
    for precision in ("high", "highest"):
        torch.set_float32_matmul_precision(precision)
        for name, compute in versions.items():
            results[name, precision] = [copy(compute(*args)) for args in groups]
    for k in range(len(groups)):
        reference = results["original", "highest"][k]
        for key in (("fused", "highest"), ("original", "high"), ("fused", "high")):
            report(f"group {k}: {key[0]} {'TF32' if key[1] == 'high' else 'FP32'} against original FP32", results[key][k], reference)
