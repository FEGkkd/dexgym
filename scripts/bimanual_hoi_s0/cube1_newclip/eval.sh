#!/usr/bin/env bash
# CPU gt_suite of one actor on the clip NEWCLIP (ground truth obs, start hold 10, nominal hand friction 0.22).
# usage: NEWCLIP=take/clip eval.sh ACTOR OUT_DIR [families...]   (default: nominal hold corner offset multi corner_wide)
set -uo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
GT=1 source "$here/env.sh"
cd "$here/../../.."
actor=$1; out=$2; shift 2
fam=("$@"); [ ${#fam[@]} -gt 0 ] || fam=(nominal hold corner offset multi corner_wide)
CUDA_VISIBLE_DEVICES="" DEXGYM_START_HOLD=10 GT_SUITE_FRICTION=${GT_SUITE_FRICTION:-0.22} \
  bash scripts/supermimic/host.sh scripts/bimanual_hoi_s0/cube1_gt/gt_suite.py --actor "$actor" --output "$out" \
  --workers ${WORKERS:-16} --families "${fam[@]}" > "$out.log" 2>&1
python3 - "$out/summary.json" <<'PY'
import json,sys
s=json.load(open(sys.argv[1])); t=s['total']; g=s['groups']
print(f"complete {t['complete']}/{t['cases']} frame0 {t['frame0_complete']}/{t['frame0_cases']} tight {t['ok_tight_fraction_mean']:.3f} | "
      + ' '.join(f"{k} {v['complete']}/{v['cases']}" for k,v in g.items()))
PY
