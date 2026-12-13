"""Re-run one case of the 72-case robustness suite and save its full trace for rendering.

usage: cube1_case_trace.py --library L --clip C --qualification Q --actor A --index N [--deploy] [--variant V] --output T.npz
"""

import argparse
from pathlib import Path

import numpy as np

from dexgym.tasks.direct.bimanual_hoi_s0.supermimic import cube1_robustness as suite
from dexgym.tasks.direct.bimanual_hoi_s0.supermimic.cube1_online import add_reference_arguments

parser = argparse.ArgumentParser()
add_reference_arguments(parser)
parser.add_argument("--qualification", type=Path, required=True)
parser.add_argument("--actor", type=Path, required=True)
parser.add_argument("--index", type=int, required=True)
parser.add_argument("--deploy", action="store_true")
parser.add_argument("--variant", type=int, default=0)
parser.add_argument("--start-stride", type=int, default=25)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
suite._init(dict(library=args.library, clip=args.clip, window=args.window, qualification=args.qualification,
                 deploy=args.deploy, actor=str(args.actor)))
scene = suite._STATE["scene"]
reference, starts = scene[2], scene[3]
# Same case list as cube1_robustness.main.
cases = []
offset = (args.variant * 7) % args.start_stride
for target in range(offset, reference.control_intervals - 50, args.start_stride):
    start = int(starts[np.argmin(np.abs(starts - target))])
    if not any(c["start"] == start for c in cases):
        cases.append(dict(group="multi_start", start=start))
for name, position, rotation, seed in (("perturb_small", (.5, 2.), (.25, 1.5), 20261206),
                                       ("perturb_medium", (2., 5.), (2., 5.), 20261207),
                                       ("perturb_large", (5., 10.), (5., 10.), 20261208)):
    for case in suite.perturbations(scene, 0, 12, position, rotation, seed + 1000 * args.variant):
        cases.append(dict(group=name, **case))
if args.deploy:
    for index, case in enumerate(cases):
        case.update(index=index, domain=suite.DEPLOY_CORNERS[index % len(suite.DEPLOY_CORNERS)])
        if args.variant:
            case["variant"] = args.variant
case = cases[args.index]
captured = {}
original = suite.physical_case


def capture(*a, **k):
    trace, report, extra = original(*a, **k)
    captured.update(trace=trace, report=report)
    return trace, report, extra


suite.physical_case = capture
row = suite.run_case(case)
np.savez(args.output, **captured["trace"])
print({k: row[k] for k in ("group", "start", "complete", "held", "controls", "domain", "rotation_deg_p50")
       if k in row}, "failure", row["failure"])
