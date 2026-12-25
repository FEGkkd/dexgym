#!/usr/bin/env bash
# The two-arm exam (MuJoCo on the CPU, the inference code and arm controller of the robot) on the first N of the 47 fitted hands, on this machine.
# Its parts are copies of the training machine's tools and are not committed (ART/exam/two, ART/exam/lab).  Leaves the graphics card alone.
# usage: [N=47] [JOBS=6] exam_two.sh TAG CHECKPOINT.actor.pt [MORE.actor.pt ...]
set -euo pipefail
tag=$1; shift; RUN=new1_z source "$(dirname "${BASH_SOURCE[0]}")/env.sh"; X=$PWD/$ART/exam; B=$X/bundles; mkdir -p "$B" "$X/out"
export TRAJ=new1 LAB_CAND_DIR=$X/lab/r3 LAB_HOME=$X/lab/home PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= \
  DEXGYM_GT_OBJECT_DELAY=2,8,1 DEXGYM_COMMAND_DELAY_PROB=0 LD_LIBRARY_PATH=$X/lab/home/teleop_ws/src/whole_body_teleop/vendor/marvin/lib \
  DEXGYM_PHYSICS_RUNTIME_OVERLAY=${OVERLAY:-/dev/shm/dexgym-v1f-seed49-runtime312}
run() { nice -n 19 bash scripts/supermimic/host.sh "$@"; }
named=(); for f in "$@"; do
  n=$(echo "$f" | sed -E 's#.*/([^/]+)/(run/)?checkpoint_([0-9]+)(\.averaged)?\.actor\.pt#\1_\3\4#'); out=$B/$n.npz
  [ -s "$out" ] || run scripts/bimanual_hoi_s0/cube1_wristobs/deploy/swap_net.py "$ART/deploy/n15_s3_a.npz" "$f" "$out" > "$X/out/$n.swap.log" 2>&1; named+=("$out=$n")
done
python3 "$X/two/two_cases.py" "$X/c/mjs_hands.npz" "${N:-47}" "$X/out/$tag.json" "${named[@]}" > /dev/null
SPEED_LOCK=${TWO_LOCK:-$HOME/.cache/dexgym_two.lock} PART=stick scripts/bimanual_hoi_s0/speedup/guard.sh nice -n 9 bash scripts/supermimic/host.sh "$X/two/wrap.py" "$X/two/check_sim_hold.py" "$1" "$ART/deploy/new1_v_42000_low.npz" "$X/out/$tag" "${JOBS:-6}" "$X/out/$tag.json" > "$X/out/$tag.log" 2>&1 || { tail -n 5 "$X/out/$tag.log"; exit 1; }
python3 - "$X/out/$tag.log" <<'P'
import collections, json, sys
groups = collections.defaultdict(list)
for line in open(sys.argv[1], errors="ignore"):
    if line.startswith("{") and '"result"' in line:
        r = json.loads(line); groups[r["name"].split("__")[0]].append(r)
for name, v in groups.items():
    print("two-arm %-32s %d / %d" % (name, sum(r["result"] == "end" for r in v), len(v)), "lost at s", sorted(round(r["ran_s"], 1) for r in v if r["result"] != "end"))
P
