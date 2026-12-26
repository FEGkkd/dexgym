#!/usr/bin/env bash
# Teacher takeover from the five failing F1 student prefixes (tools/s0_gt12_d435_1218, chris 2026-12-18):
# usage: takeover651.sh ACTOR OUTDIR [CUTS=645,650,651,660]    -> OUTDIR/<prefix>/<cut>/summary.json + trace.npz
set -eu
actor=$(realpath "$1"); out=$(realpath -m "$2"); cuts=${3:-645,650,651,660}
here="$(cd "$(dirname "$0")" && pwd)"; repo="$(cd "$here/../../.." && pwd)"
lab=$HOME/dexgym/tools/s0_gt12_d435_1218
model=$lab/../s0_sim2sim_lab_20261218/lab.xml.pre_calib_20261218  # the model the F1 prefixes were recorded with (lab.xml was recalibrated 12-18 11:34 UTC)
bridge=$HOME/dexgym/worktrees/cube1-single-traj/artifacts/cube1_v3/sim2sim_08500_20261212/build/libteleop_core_bridge.so
mkdir -p "$out"
for t in f1_normal_1201 f1_busy_1201 f1_busy_1202 f1_busy_1203 f1_load_1203; do
  (GT=1 source "$here/env.sh"; cd "$lab"
   export K=$lab GT12ROOT=$lab MODE=teacher PREFIX651=$t CUTS=$cuts GT_SUITE_FRICTION=0.22 SIM2SIM_HAND_FRICTION=0.22 \
     DEXGYM_START_HOLD=10 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
   unset DEXGYM_DOMAIN_FRICTION_FACTORS DEXGYM_TEACHER_OBS
   nice -n 7 bash "$repo/scripts/supermimic/host.sh" "$here/switch651_any.py" "$actor" "$out/$t" --model "$model" \
     --bridge-lib "$bridge" --hand-friction .22 --after-failure 0 ${TAKEOVER_EXTRA:-} > "$out/$t.log" 2>&1) &
done
wait
python3 - "$out" <<'P'
import json, sys, numpy as np
from pathlib import Path
rows = []
for s in sorted(Path(sys.argv[1]).glob("*/*/summary.json")):
    j = json.loads(s.read_text()); d = np.load(s.parent / "trace.npz"); p, r = d["object_position_mm"], d["object_rotation_deg"]
    cut = j["prefix_steps"]; n = len(p); ok = (p <= 10) & (r <= 15)
    rows.append(dict(prefix=s.parent.parent.name, cut=cut, pre_deg=round(float(r[cut - 1]), 2), n=n,
                     ok681_690=bool(n >= 690 and ok[680:690].all()), full=bool(j["complete"] and n == 944 and ok[-1])))
json.dump(rows, open(Path(sys.argv[1]) / "takeover.json", "w"), indent=1)
for cut in sorted({x["cut"] for x in rows}):
    v = [x for x in rows if x["cut"] == cut]
    print("cut", cut, "pre_deg", [x["pre_deg"] for x in v], "ok681_690", sum(x["ok681_690"] for x in v), "full", sum(x["full"] for x in v), "/", len(v))
P
