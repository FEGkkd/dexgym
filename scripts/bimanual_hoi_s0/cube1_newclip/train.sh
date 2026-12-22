#!/usr/bin/env bash
# New single-trajectory teacher on the clip NEWCLIP with the gt16@53000 recipe minus its clip-specific windows
# (reset focus 560-720, rigid-reset frames 100-900, F1 takeover).
# usage: NEWCLIP=take/clip train.sh NAME END_ITER [extra v1g_train args...]
#        RESUME=1 ... resumes; WARM=checkpoint.pt warm-starts (default gt16@53000, learner only); WARM=none trains
#        from iteration 0; HEAVY=0 leaves out the takeover-style disturbances (command delay, arm calibration,
#        rigid resets, object delay, kicks, 10 mm/10 deg reset noise) for a from-scratch first stage; HEAVY=mid uses
#        about half of them and ramps them in with the sensing curriculum RAMP="FIRST LAST" (DEXGYM_DISTURBANCE_RAMP).
#        Dynamics randomization (friction, mass, stiffness, damping, finger lag, arm spread) is always on.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
GT=1 source "$here/env.sh"
cd "$here/../../.."
name=$1; end=$2; shift 2
out=$PWD/artifacts/cube1_newclip/runs/$name
mkdir -p "$(dirname "$out")"
scratch=${DEXGYM_SCRATCH_ROOT:-/dev/shm}/cube1new.$name; mkdir -p "$scratch"; chmod 700 "$scratch"
export DEXGYM_REPLAY_SCRATCH=$scratch
steps=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['native']['total_frames']-1)" "$Q")
# gt16 dynamics/observation robustness (ground-truth obs, delayed object pose, start hold 10 controls).
export DEXGYM_START_HOLD=10 DEXGYM_DOMAIN_FRICTION_FACTORS=${FRICTION_FACTORS:-0.2857,0.38} DEXGYM_FINGER_LAG=0.005,0.025 \
  DEXGYM_ARM_SPREAD=0.4 DEXGYM_DOMAIN_MASS=0.2 DEXGYM_DOMAIN_STIFFNESS=0.25 DEXGYM_DOMAIN_DAMPING=0.3 \
  DEXGYM_COMMAND_DELAY_PROB=0.45 DEXGYM_COMMAND_DELAY_MAX=3 DEXGYM_ARM_CALIBRATION=3,1.5 \
  DEXGYM_ARM_CALIBRATION_PIVOT=0.04,-0.40,0.07 DEXGYM_GT_OBJECT_DELAY=2,8,0.8 \
  DEXGYM_RESET_RIGID=${RESET_RIGID:-40,20,0.45,100,$((steps - 30))}
heavy=(--reset-object-noise 10 10 0.5 --object-kicks 0.015 0.15 2.5)
if [ "${HEAVY:-1}" = mid ]; then  # medium disturbances, ramped in with the sensing curriculum (RAMP)
  export DEXGYM_COMMAND_DELAY_PROB=0.25 DEXGYM_COMMAND_DELAY_MAX=2 DEXGYM_ARM_CALIBRATION=2,0.75 \
    DEXGYM_GT_OBJECT_DELAY=2,5,0.5 DEXGYM_RESET_RIGID=${RESET_RIGID:-20,10,0.25,100,$((steps - 30))} \
    DEXGYM_DISTURBANCE_RAMP=1
  heavy=(--reset-object-noise 6 6 0.5 --object-kicks 0.01 0.1 1.5); fi
if [ "${HEAVY:-1}" = 0 ]; then
  unset DEXGYM_COMMAND_DELAY_PROB DEXGYM_COMMAND_DELAY_MAX DEXGYM_ARM_CALIBRATION DEXGYM_ARM_CALIBRATION_PIVOT \
    DEXGYM_GT_OBJECT_DELAY DEXGYM_RESET_RIGID
  heavy=(--reset-object-noise 3 3 0.5); fi
# A warm-started gt16 world model has only seen the old clip: fit it alone on new-clip data first (absolute iteration).
WARM=${WARM:-$GT16/checkpoint_53000.pt}
if [ "$WARM" = none ]; then unset DEXGYM_WM_ONLY_UNTIL; lr=(${ACTOR_LR_SCALE:+--actor-lr-scale $ACTOR_LR_SCALE})
else export DEXGYM_WM_ONLY_UNTIL=${WM_ONLY_UNTIL:-53200}; lr=(--actor-lr-scale ${ACTOR_LR_SCALE:-0.5}); fi
args=(--finger-contact-weight 0.09 --finger-contact-min 3 --finger-contact-threshold-mm 10
 --rotation-recovery 0.20 45 --smoothness-scale 12000 --action-ema-alpha 0.3 --wrist-ema-alpha 0.2
 --tf32-matmul --adaptive-reset-fraction ${ADAPTIVE_FRACTION:-0.5} --object-smoothness 0.25 1.0 0.03
 --wm-cuda-graph --wm-small-matmul --robustness-ramp ${RAMP:-2000 4000} --arm-ramp ${ARM_RAMP:-3000 5000} --abd-penalty 1.0
 --training-rotation-termination-deg 60 --cube1-contact-transfer --cube1-start-jitter 2 1 0.8
 --static-starts 0.5 "${lr[@]}" "${heavy[@]}")
# RESET_FOCUS="FIRST LAST PROB" fixed phase window (default 0 100 0.25); RESET_FOCUS=none turns it off.
[ "${RESET_FOCUS:-}" = none ] || args+=(--reset-focus ${RESET_FOCUS:-0 100 0.25})
# ADAPTIVE_FIRST: frame-zero reset share; ADAPTIVE_BOUNDS="CAP FLOOR": how hard the sampler leans on difficult phases.
[ -z "${ADAPTIVE_FIRST:-}" ] || args+=(--adaptive-reset-first-fraction $ADAPTIVE_FIRST)
[ -z "${ADAPTIVE_BOUNDS:-}" ] || args+=(--adaptive-reset-bounds $ADAPTIVE_BOUNDS)
# PRECISION="W_POS SIGMA_MM W_ROT SIGMA_DEG": narrow object position/rotation bonuses (from the M2 multi-clip run).
if [ -n "${PRECISION:-}" ]; then p=($PRECISION); args+=(--position-precision ${p[0]} ${p[1]} --rotation-precision ${p[2]} ${p[3]}); fi
# WM_WARMUP: world-model-only iterations at the start of a from-scratch run (default 500).
[ -z "${WM_WARMUP:-}" ] || export DEXGYM_WM_WARMUP_ITERS=$WM_WARMUP
# LIGHT=1: actor-only saves (no 10 GB replay; learner .pt only at the end), no timed recovery saves.
if [ "${LIGHT:-0}" = 1 ]; then export DEXGYM_LIGHT_CKPT=1; args+=(--recovery-seconds 1e9); fi
# STAGES='[{"at":2500,"rot_term_deg":30,...}]': in-process stage switches (supermimic/stages.py).
[ -z "${STAGES:-}" ] || export DEXGYM_STAGES="$STAGES"
if [ "${RESUME:-0}" = 1 ]; then start=(--resume latest); else
  test ! -e "$out/manifest.json" || { echo "exists: $out"; exit 3; }
  if [ "$WARM" = none ]; then start=(); else start=(--warm-start "$WARM"); fi
  { echo "NEWCLIP=$CLIP WARM=$WARM HEAVY=${HEAVY:-1}"; env | grep ^DEXGYM_ | sort; printf '%s\n' "${args[*]} $*"; } > "$out.args"; fi
date -Is
exec bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train --object cube1 \
  --library "$LIBRARY" --clip "$CLIP" --qualification "$Q" --output "$out" --iterations "$end" \
  --evaluation-interval ${EVAL_INTERVAL:-500} --external-evaluation --wm-updates ${WM_UPDATES:-5} --wm-batch ${WM_BATCH:-1024} ${HORIZON:+--horizon $HORIZON} "${start[@]}" "${args[@]}" "$@"
