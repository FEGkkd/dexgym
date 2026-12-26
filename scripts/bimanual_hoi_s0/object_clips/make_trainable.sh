#!/usr/bin/env bash
# Recorded clip -> trainable clip, without hand-set frames: support graph -> grip timing -> simulated grip search in the
# frames where one hand carries the object alone -> one grip per hand that holds in every tilt of its carry -> start-state qualification.
# usage: make_trainable.sh LIBRARY CLIP NEW_CLIP [grip friction, default .22]     (needs ~8 GB of GPU memory, more in the second search)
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
    # People often move their fingers up an object while they stand it on the table: look at those hand poses as well.
    late = [min(entry["stand"] + k, entry["leave"][1]) for k in (0, 6, 14)] if "stand" in entry else []
    frames = {int(round(x)) for x in np.linspace(first + 5, last - 5, 8 - len(late))} | set(late)
    print(side, -1 if entry["table_frame"] is None else entry["table_frame"], *sorted(frames))
PY
search() {  # NAME SIDE TABLE_FRAME FRAMES... -- EXTRA ARGUMENTS
  local name=$1 side=$2 table=$3 frames=(); shift 3
  while [ "$1" != -- ]; do frames+=("$1"); shift; done; shift
  [ "$table" -lt 0 ] || set -- "$@" --table-frame "$table"
  $run $here/grasp_search.py --library "$library" --clip "$clip" --frames "${frames[@]}" --friction "$friction" \
    --only "$side" --output "$work/$name.json" "$@" < /dev/null > "$work/$name.log" 2>&1
}
if [ -z "${GRIPS_READY:-}" ]; then  # GRIPS_READY=1: no search. A left.json or right.json that is already there is kept.
# 1. Any grip at single frames; both hands at the same time.
while read -r side table frames; do
  [ ! -s "$work/$side.json" ] || continue
  search "${side}_single" "$side" "$table" $frames -- --iterations ${ITERATIONS:-30} --samples ${SAMPLES:-160} &
done < "$work/frames.txt"
wait
python3 - "$work" <<'PY' > "$work/refine.txt"
import json, sys
from pathlib import Path
work = Path(sys.argv[1])
for side, entry in json.loads((work / "plan.json").read_text())["hands"].items():
    if (work / f"{side}.json").exists():
        continue
    rows = [r for r in json.loads((work / f"{side}_single.json").read_text())["rows"] if r["holds_at_some_friction"]]
    if not rows:
        sys.exit(f"No {side}-hand grip holds the object alone: lighter object, higher friction or another grasp is needed")
    rows = sorted(rows, key=lambda r: r["friction"])[:4]
    print(side, -1 if entry["table_frame"] is None else entry["table_frame"], *(r["frame"] for r in rows), "--", *entry["loads"])
PY
cat "$work/refine.txt"
# 2. The best of them, refined until one grip holds in all orientations the hand has to carry the object through.
while read -r side table rest; do
  search "$side" "$side" "$table" ${rest%% --*} -- --loads ${rest##*-- } --start "$work/${side}_single.json" \
    --iterations ${REFINE_ITERATIONS:-80} --samples ${REFINE_SAMPLES:-512} --finger .5 --wrist-mm 40 --wrist-deg 25 &
done < "$work/refine.txt"
wait
fi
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
