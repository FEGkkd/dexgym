#!/usr/bin/env bash
# Stage 1 distillation on the training machine, inside ../remote.sh: run.sh --teacher T.actor.pt --out DIR [dagger.py args...]
# The environment is the Teacher's training environment (../train.sh) at full strength. The cube pose is exact here: the
# Teacher labels from it, and dagger.py makes the Student's cube cloud late itself.
set -euo pipefail
here="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"; cd "$here/../../../.."
GT=1 source "$here/../env.sh"
last=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['native']['total_frames']-31)" "$Q")
export DEXGYM_GT_OBS=1 DEXGYM_START_HOLD=10 DEXGYM_DOMAIN_FRICTION_FACTORS=0.2857,0.5715 DEXGYM_FINGER_LAG=0.005,0.025 \
  DEXGYM_ARM_SPREAD=0.4 DEXGYM_DOMAIN_MASS=0.2 DEXGYM_DOMAIN_STIFFNESS=0.25 DEXGYM_DOMAIN_DAMPING=0.3 \
  DEXGYM_COMMAND_DELAY_PROB=0.45 DEXGYM_COMMAND_DELAY_MAX=3 DEXGYM_ARM_CALIBRATION=3,1.5 \
  DEXGYM_ARM_CALIBRATION_PIVOT=0.04,-0.40,0.07 DEXGYM_DISTURBANCE_RAMP=1 DEXGYM_OBJECT_PUSH=0.01,1.0,0.020,5,25 \
  DEXGYM_RESET_RIGID=15,15,0.3,0,$last DEXGYM_RESET_BANK=$PWD/artifacts/cube_easy3/banks/train_a.npz \
  DEXGYM_RESET_BANK_PROB=0.2 DEXGYM_CAPTURE_ARENA_GB=${ARENA_GB:-4}
unset DEXGYM_GT_OBJECT_DELAY
exec bash scripts/supermimic/host.sh "$here/dagger.py" "$@"
