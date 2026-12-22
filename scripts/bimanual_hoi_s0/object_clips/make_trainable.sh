#!/usr/bin/env bash
# Recorded clip -> trainable clip, without hand-set frames: support graph -> grip timing -> simulated grip search in the
# frames where one hand carries the object alone -> one fixed grip per hand -> start-state qualification.
# usage: make_trainable.sh LIBRARY CLIP NEW_CLIP [grip friction, default .22]     (needs ~4 GB of GPU memory)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; library=$(realpath "$1"); clip=$2; new=$3; friction=${4:-.22}
export LIBRARY=$library NEWCLIP=$new GT=1; source "$here/../cube1_newclip/env.sh"
cd "$here/../../.."; run="bash scripts/supermimic/host.sh"; work=$library/checks/$new; mkdir -p "$work" "$(dirname "$Q")"
export DEXGYM_CUBE1_TIME_STRETCH=1
CUDA_VISIBLE_DEVICES="" $run $here/plan_grips.py "$library" "$clip" "$work/plan.json"
python3 - "$work/plan.json" <<'PY' > "$work/frames.txt"
import json, sys
import numpy as np
for side, entry in json.load(open(sys.argv[1]))["hands"].items():
    first, last = entry["carry"]
    print(side, -1 if entry["table_frame"] is None else entry["table_frame"], *sorted({int(round(x)) for x in np.linspace(first + 5, last - 5, 8)}))
PY
while read -r side table frames; do  # both hands at the same time
  [ "$table" -ge 0 ] && clear="--table-frame $table" || clear=""
  $run $here/grasp_search.py --library "$library" --clip "$clip" --frames $frames --friction "$friction" \
    --iterations ${ITERATIONS:-30} --samples ${SAMPLES:-160} --output "$work/$side.json" --only $side $clear \
    < /dev/null > "$work/$side.log" 2>&1 &
done < "$work/frames.txt"
wait
tail -qn 1 "$work"/{left,right}.log 2>/dev/null || true
python3 - "$work" <<'PY'
import json, sys
from pathlib import Path
work = Path(sys.argv[1]); plan = json.loads((work / "plan.json").read_text())
for side, entry in plan["hands"].items():
    rows = [r for r in json.loads((work / f"{side}.json").read_text())["rows"] if r["holds_at_some_friction"]]
    if not rows:
        sys.exit(f"No {side}-hand grip holds the object alone: lighter object, higher friction or another grasp is needed")
    best = min(rows, key=lambda r: (r["friction"], -r["share_of_final_samples_holding"], r["best"]["position_mm"]))
    entry.update(grip=f"{side}.json", frame=best["frame"], holds_at_friction=best["friction"])
    print(side, "grip from frame", best["frame"], "holds down to friction", best["friction"], ";",
          len(rows), "candidate frames hold")
(work / "plan.json").write_text(json.dumps(plan, indent=1))
PY
CUDA_VISIBLE_DEVICES="" $run scripts/data/repair_one_hand_grips.py "$library" "$clip" "$new" "$work/plan.json"
export DEXGYM_CUBE1_TIME_STRETCH=1.5
$run scripts/bimanual_hoi_s0/cube1_newclip/qualify.py --library "$library" --clip "$new" --output "$(dirname "$Q")" \
  --native-workers 8 --warp-workers 3
