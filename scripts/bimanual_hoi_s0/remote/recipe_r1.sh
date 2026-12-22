#!/bin/bash
# Recipe R1: stage 1 = a_mid2 (0→2500); stage 2 in-process at 2500: rot termination 30°, rot precision 0.25,
# moderate adaptive resets (cap .2), fixed focus off, WM 2048×5. Usage: recipe_r1.sh NAME CLIP [END]
# Every setting can be overridden from the environment.
cd "$(dirname "$(readlink -f "$0")")/../../.."
# METHOD=m1: no hand-set stage; the competence controller drives resets, tolerance, disturbance level and WM budget.
if [ "${METHOD:-}" = m1 ]; then
  export DEXGYM_COMPETENCE=${COMPETENCE:-'{}'} STAGES='[]' PRECISION="0.15 10 0.25 10" RESET_FOCUS=none \
    ADAPTIVE_FRACTION=0.6 ADAPTIVE_FIRST=0.15 ADAPTIVE_BOUNDS="0.2 0.3"
fi
export NEWCLIP=$2 WARM=${WARM:-none} HEAVY=${HEAVY:-mid} RAMP=${RAMP:-"500 2500"} ARM_RAMP=${ARM_RAMP:-"1500 3000"} \
  PRECISION=${PRECISION:-"0.15 10 0.15 10"} WM_WARMUP=${WM_WARMUP:-250} WM_UPDATES=${WM_UPDATES:-10} \
  WM_BATCH=${WM_BATCH:-2048} EVAL_INTERVAL=${EVAL_INTERVAL:-500} LIGHT=1
export STAGES=${STAGES:-'[{"at":2500,"rot_term_deg":30,"rot_precision":[0.25,10],"reset":{"first_frame_fraction":0.15,"uniform_rsi_fraction":0.25,"adaptive_rsi_fraction":0.6,"max_adaptive_bin_probability":0.2,"uniform_floor_fraction":0.3},"reset_focus":null,"wm_batches":5}]'}
exec bash scripts/bimanual_hoi_s0/cube1_newclip/train.sh $1 ${3:-5000} ${SEED:+--seed $SEED} > artifacts/cube1_newclip/logs/$1.log 2>&1
