#!/usr/bin/env bash
# The training-simulator exam of watch_k1.sh on this machine: M robots per actor, hands fitted to the real robot (ke3), the block placed as on the
# robot, whole clip; every actor gets the same robots. The exam tool itself (croll_local.py, a copy of the training machine's croll4.py) is not committed.
# usage: [M=256] [SEED=400] exam.sh TAG CHECKPOINT.actor.pt [MORE.actor.pt ...]     prints one line per actor; about 2 minutes for 8 actors
set -euo pipefail
tag=$1; shift; RUN=new1_z source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export EXAM_DIR=$PWD/$ART/exam/c SPEED_LOCK=${EXAM_LOCK:-$HOME/.cache/dexgym_exam.lock}
python3 - "$EXAM_DIR/$tag.json" "${M:-256}" "${SEED:-400}" "$@" <<'P'
import json, os, sys
out, m, seed, files = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4:]
name = lambda f: "/".join(p for p in f.split("/")[-3:] if p != "run").replace(".actor.pt", "").replace("checkpoint_", "")
json.dump(dict(m=m, seed=seed, hands="ke3_hands.npz", start=[0, 6, 0, 8], files={name(f): os.path.abspath(f) for f in files},
               groups=[dict(name=name(f), nets=[[0, name(f)]]) for f in files]), open(out, "w"))
P
for v in $(env | grep -oE '^DEXGYM_[A-Z0-9_]*(RESET_BANK|RESET_BANK_PROB|RESET_RIGID|GAP_RAMP|WM_[A-Z_]*|FRESH[A-Z_]*|STAGES|OBJECT_PUSH|FINGER_STOP|FUSED_[A-Z]*|AVERAGED_ACTOR)='); do unset "${v%=}"; done
export DEXGYM_SKIN_RANGE=0.1,3,0.9,1 DEXGYM_GLOVE_MM=0,3.5 DEXGYM_CAPTURE_ARENA_GB=${ARENA:-2.5} \
  DEXGYM_PHYSICS_RUNTIME_OVERLAY=${OVERLAY:-/dev/shm/dexgym-v1f-seed49-runtime312}
scripts/bimanual_hoi_s0/speedup/guard.sh bash scripts/supermimic/host.sh "$EXAM_DIR/croll_local.py" "$tag" > "$EXAM_DIR/$tag.log" 2>&1 || { tail -n 5 "$EXAM_DIR/$tag.log"; exit 1; }
grep "| lost" "$EXAM_DIR/$tag.log" | cut -c1-170
