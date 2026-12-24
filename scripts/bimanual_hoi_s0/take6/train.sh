#!/usr/bin/env bash
# One take6 training from scratch.  Curriculum of the earlier take6 runs (competence controller, remote/recipe_r1.sh METHOD=m1) with the
# observation, camera errors, batch and number of environments of the real-robot policies (cube1_wristobs).
# Friction 0.30 to 0.50 (chris 2026-12-23); medium disturbances; every setting is the same for every REF and ARCH.
# usage (training machine, inside remote.sh): REF=held ARCH=B train.sh NAME END [extra v1g_train args...]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; cd "$here/../../.."
source "$here/env.sh"
name=$1; end=$2; shift 2
out=$PWD/artifacts/cube_take6/runs/$name; mkdir -p "$(dirname "$out")"
test ! -e "$out/manifest.json" || { echo "exists: $out"; exit 3; }
export DEXGYM_REPLAY_SCRATCH=${DEXGYM_SCRATCH_ROOT:-/dev/shm}/take6.$name; mkdir -p "$DEXGYM_REPLAY_SCRATCH"
last=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['native']['total_frames']-31)" "$Q")
export DEXGYM_DOMAIN_FRICTION_FACTORS=${FRICTION:-0.4286,0.7143} DEXGYM_FINGER_LAG=0.005,0.04 DEXGYM_ARM_SPREAD=0.4 DEXGYM_DOMAIN_MASS=0.2 \
  DEXGYM_DOMAIN_STIFFNESS=0.25 DEXGYM_DOMAIN_DAMPING=0.3 DEXGYM_COMMAND_DELAY_PROB=0.25 DEXGYM_COMMAND_DELAY_MAX=2 \
  DEXGYM_ARM_CALIBRATION=2,0.75 DEXGYM_ARM_CALIBRATION_PIVOT=0.04,-0.40,0.07 DEXGYM_RESET_RIGID=10,10,0.25,0,$last \
  DEXGYM_OBJECT_PUSH=0.01,0.6,0.010,5,25 DEXGYM_DISTURBANCE_RAMP=1
export DEXGYM_COMPETENCE=${COMPETENCE:-'{"friction_easy":[0.8,1.0],"late_wm_batches":0}'} DEXGYM_STAGES='[]'
export DEXGYM_EPISODE_CAP=${EPISODE_CAP-200,500}  # practice spread evenly: full-length episodes gave the opening 12 % instead of 25 %
export DEXGYM_ACTOR_AVERAGE=0.998 DEXGYM_DEPTH_POSES=5 DEXGYM_DEPTH_BATCH=5120
export DEXGYM_CAPTURE_ARENA_GB=${ARENA_GB:-24} DEXGYM_LIGHT_CKPT=1 DEXGYM_LIGHT_LEARNER_EVERY=1000 DEXGYM_WM_WARMUP_ITERS=250
args=(--finger-contact-weight 0.09 --finger-contact-min 3 --finger-contact-threshold-mm 10
 --rotation-recovery 0.20 45 --position-precision 0.15 10 --rotation-precision 0.25 10 --smoothness-scale 12000
 --action-ema-alpha 0.3 --wrist-ema-alpha 0.2 --tf32-matmul --wm-cuda-graph --wm-small-matmul
 --adaptive-reset-fraction 0.6 --adaptive-reset-first-fraction 0.15 --adaptive-reset-bounds 0.2 0.3 --object-smoothness 0.25 1.0 0.03
 --robustness-ramp 500 2500 --arm-ramp 1500 3000 --abd-penalty 1.0 --training-rotation-termination-deg 60 --cube1-contact-transfer
 --cube1-start-jitter 2 1 0.8 --static-starts 0.5 --reset-object-noise 6 6 0.5 --object-kicks 0.01 0.1 1.5 --recovery-seconds 1e9)
{ echo "REF=$REF ARCH=$ARCH END=$end"; env | grep ^DEXGYM_ | sort; printf '%s\n' "${args[*]} $*"; } > "$out.args"
exec bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train --object cube1 \
  --library "$LIBRARY" --clip "$CLIP" --qualification "$Q" --output "$out" --iterations "$end" --evaluation-interval 500 \
  --external-evaluation --wm-updates ${WM_UPDATES:-10} --wm-batch ${WM_BATCH:-2048} --horizon 32 \
  --num-envs ${ENVS:-12288} --buffer-steps ${BUFFER:-1000} "${args[@]}" "$@"
