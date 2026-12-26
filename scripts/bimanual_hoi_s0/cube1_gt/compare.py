"""One line per evaluated actor: completion, band adherence, nominal accuracy and failure groups.

usage: compare.py EVAL_DIR...
"""

import json
import sys
from pathlib import Path

import numpy as np


def line(path):
    path = Path(path)
    rows = [r for r in json.loads((path / "cases.json").read_text()) if r["group"] != "stress"]
    stress = [r for r in json.loads((path / "cases.json").read_text()) if r["group"] == "stress"]
    nominal = next(r for r in rows if r["group"] == "nominal")
    fails = {}
    for r in rows:
        if not r["complete"]:
            fails[r["group"]] = fails.get(r["group"], 0) + 1
    rot = np.asarray(nominal["trace"]["rotation_deg"])
    first = [r["first_deviation_loose"] if r["first_deviation_loose"] is not None else 934 for r in rows
             if r["group"] != "multi_start"]
    return dict(
        name=path.name, complete=f'{sum(r["complete"] for r in rows)}/{len(rows)}',
        ok_loose=round(float(np.mean([r["ok_loose_fraction"] for r in rows])), 3),
        ok_tight=round(float(np.mean([r["ok_tight_fraction"] for r in rows])), 3),
        frame0_first_dev_median=float(np.median(first)),
        frame0_never_deviate=sum(f >= 934 for f in first),
        nominal_rot_rms=round(nominal["rotation_deg_rms"], 2), nominal_pos_rms=round(nominal["position_mm_rms"], 2),
        nominal_rot_max_700_800=round(float(rot[700:800].max()), 1) if len(rot) > 700 else None,
        stress=f'{sum(r["complete"] for r in stress)}/{len(stress)}' if stress else None, fails=fails)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        if not (Path(arg) / "cases.json").exists():
            continue
        print(json.dumps(line(arg)))
