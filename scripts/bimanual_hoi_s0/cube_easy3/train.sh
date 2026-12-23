#!/usr/bin/env bash
# Teacher for candidate 3 (adjusted start): the gt16 recipe plus sustained pushes and twists, stronger hits and
# hand-placed starts with a large placement error.
# usage (training machine, inside remote.sh): WARM=none|checkpoint.pt train.sh NAME END_ITER [extra v1g_train args...]
#   WARM=none trains from iteration 0; a checkpoint continues at its own iteration (gt16: 53000, so END=83000 is 30000 more).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; cd "$here/../../.."
GT=1 source "$here/env.sh"
name=$1; end=$2; shift 2
runs=$PWD/$ART/runs; out=$runs/$name; mkdir -p "$runs"
test ! -e "$out/manifest.json" || { echo "exists: $out"; exit 3; }
export DEXGYM_REPLAY_SCRATCH=${DEXGYM_SCRATCH_ROOT:-/dev/shm}/easy3.$name; mkdir -p "$DEXGYM_REPLAY_SCRATCH"
last=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['native']['total_frames']-31)" "$Q")
# Domain randomization, every episode: hand-cube friction 0.20-0.40, cube mass, finger stiffness and damping, finger lag,
# arm lag and speed, late commands, right-arm calibration, late cube pose.
export DEXGYM_START_HOLD=10 DEXGYM_DOMAIN_FRICTION_FACTORS=0.2857,0.5715 DEXGYM_FINGER_LAG=0.005,0.025 DEXGYM_ARM_SPREAD=0.4 \
  DEXGYM_DOMAIN_MASS=0.2 DEXGYM_DOMAIN_STIFFNESS=0.25 DEXGYM_DOMAIN_DAMPING=0.3 \
  DEXGYM_COMMAND_DELAY_PROB=0.45 DEXGYM_COMMAND_DELAY_MAX=3 DEXGYM_ARM_CALIBRATION=3,1.5 \
  DEXGYM_ARM_CALIBRATION_PIVOT=0.04,-0.40,0.07 DEXGYM_GT_OBJECT_DELAY=2,8,0.8
# NOISE=1: the policy also sees the cube pose with calibration error and noise (about 7 mm / 3.5 deg) and noisy finger angles.
[ "${NOISE:-0}" = 0 ] || export DEXGYM_GT_OBS_NOISE=1
# Disturbances, ramped in over RAMP: pushes up to 1 N and 20 mN m for 0.1-0.5 s about every 2 s, hits up to 0.25 m/s and
# 4 rad/s, hand-placed starts (25 mm / 40 deg asked), hands and cube displaced together, cube displaced in the hands.
export DEXGYM_DISTURBANCE_RAMP=1 DEXGYM_OBJECT_PUSH=${PUSH:-0.01,1.0,0.020,5,25} DEXGYM_RESET_RIGID=15,15,0.3,0,$last \
  DEXGYM_RESET_BANK=$PWD/$ART/banks/train_a.npz DEXGYM_RESET_BANK_PROB=0.2
export DEXGYM_CAPTURE_ARENA_GB=${ARENA_GB:-24} DEXGYM_LIGHT_CKPT=1 DEXGYM_LIGHT_LEARNER_EVERY=1000
if [ "${WARM:?set WARM=none or a checkpoint}" = none ]; then
  ramp=(${RAMP:-500 4000}); arm=(${ARM_RAMP:-1500 4000}); start=(); export DEXGYM_WM_WARMUP_ITERS=250
else
  ramp=(${RAMP:-53500 57000}); arm=(3000 5000); start=(--warm-start "$WARM" --actor-lr-scale ${ACTOR_LR_SCALE:-1.0})
  export DEXGYM_WM_ONLY_UNTIL=${WM_ONLY_UNTIL:-53200}; fi
args=(--finger-contact-weight 0.09 --finger-contact-min 3 --finger-contact-threshold-mm 10
 --rotation-recovery 0.20 45 --position-precision 0.15 10 --rotation-precision ${ROT_PRECISION:-0.15 10} --smoothness-scale 12000
 --action-ema-alpha 0.3 --wrist-ema-alpha 0.2 --tf32-matmul --wm-cuda-graph --wm-small-matmul
 --adaptive-reset-fraction 0.5 --object-smoothness 0.25 1.0 0.03 --robustness-ramp "${ramp[@]}" --arm-ramp "${arm[@]}"
 --abd-penalty 1.0 --training-rotation-termination-deg ${ROT_LIMIT:-60} --cube1-contact-transfer --cube1-start-jitter 4 3 0.8
 --static-starts 0.5 --reset-object-noise 12 20 0.5 --object-kicks 0.015 0.25 4.0 --recovery-seconds 1e9)
{ echo "WARM=$WARM END=$end"; env | grep ^DEXGYM_ | sort; printf '%s\n' "${args[*]} $*"; } > "$out.args"
exec bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train --object cube1 \
  --library "$LIBRARY" --clip "$CLIP" --qualification "$Q" --output "$out" --iterations "$end" --evaluation-interval 1000 \
  --external-evaluation --wm-updates ${WM_UPDATES:-10} --wm-batch ${WM_BATCH:-2048} \
  --horizon ${HORIZON:-32} --num-envs ${ENVS:-12288} --buffer-steps ${BUFFER:-1000} "${start[@]}" "${args[@]}" "$@"
