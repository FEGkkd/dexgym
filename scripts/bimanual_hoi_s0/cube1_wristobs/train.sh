#!/usr/bin/env bash
# From-scratch teacher with the wrist-frame observation on the gt16 trajectory, with the settings of the chosen candidate 3
# teacher (cube_easy3 teacher_e): same rewards, randomization, disturbances, batch 2048 x 10, horizon 32, 12288 environments.
# Different by design: DEXGYM_WRIST_OBS with sensing noise instead of exact observations, no warm start (ramps start at 0).
# DISTURB=mid (default; chris, 2026-12-23: this run only asks whether the observation can be learned) takes about half of the
# disturbances and of the sensing noise; DISTURB=full is candidate 3's level.  The delay range of the cube pose, 40-160 ms,
# belongs to the observation design and stays; dynamics randomization (friction, mass, joints, arm) stays too.
# TRAJ=new1 (chris, 2026-12-23): the policy itself will run on the real robot with live camera tracking of the cube, no
# distillation. The cube pose therefore has the tracker's errors (DEXGYM_VISION_CUBE) at full size and is always 2-8 controls
# late; pushes, hits, start offsets and command delays stay at DISTURB=mid.  Hand-placed starts from the clip's bank.
# STAGES: in-process switches (supermimic/stages.py).
# FRICTION=0.2857,1.7143 FRICTION_POWER=1.5 (new1_d, 2026-12-23): block-on-finger friction 0.2-1.2 instead of 0.2-0.4, slippery end drawn more
# often. In three robot runs the block did not turn in the hands; the lab shows the same at friction 1.0, never at 0.2-0.6.
# usage (training machine, inside remote.sh): [TRAJ=new1] [WARM=checkpoint.pt] train.sh NAME END_ITER [extra v1g_train args...]
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; cd "$here/../../.."
source "$here/env.sh"
name=$1; end=$2; shift 2
runs=$PWD/$ART/runs; out=$runs/$name; mkdir -p "$runs"
test ! -e "$out/manifest.json" || { echo "exists: $out"; exit 3; }
export DEXGYM_REPLAY_SCRATCH=${DEXGYM_SCRATCH_ROOT:-/dev/shm}/wristobs.$name; mkdir -p "$DEXGYM_REPLAY_SCRATCH"
last=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['native']['total_frames']-31)" "$Q")
export DEXGYM_DOMAIN_FRICTION_FACTORS=${FRICTION:-0.2857,0.5715} DEXGYM_DOMAIN_FRICTION_POWER=${FRICTION_POWER:-1} DEXGYM_FINGER_LAG=0.005,0.025 DEXGYM_ARM_SPREAD=0.4 \
  DEXGYM_DOMAIN_MASS=0.2 DEXGYM_DOMAIN_STIFFNESS=0.25 DEXGYM_DOMAIN_DAMPING=0.3 \
  DEXGYM_COMMAND_DELAY_PROB=0.45 DEXGYM_COMMAND_DELAY_MAX=3 DEXGYM_ARM_CALIBRATION=3,1.5 \
  DEXGYM_ARM_CALIBRATION_PIVOT=0.04,-0.40,0.07 DEXGYM_GT_OBJECT_DELAY=2,8,0.8
export DEXGYM_DISTURBANCE_RAMP=1 DEXGYM_OBJECT_PUSH=0.01,2.0,0.040,5,25 DEXGYM_RESET_RIGID=15,15,0.3,0,$last
hits=(--reset-object-noise 12 20 0.5 --object-kicks 0.015 0.25 4.0)
if [ "${DISTURB:-mid}" = mid ]; then
  export DEXGYM_COMMAND_DELAY_PROB=0.25 DEXGYM_COMMAND_DELAY_MAX=2 DEXGYM_ARM_CALIBRATION=2,0.75 DEXGYM_GT_OBJECT_DELAY=2,8,0.5 \
    DEXGYM_SENSING_NOISE=0.5 DEXGYM_OBJECT_PUSH=0.01,0.6,0.010,5,25 DEXGYM_RESET_RIGID=10,10,0.25,0,$last
  hits=(--reset-object-noise 6 6 0.5 --object-kicks 0.01 0.1 1.5); fi
[[ "$TRAJ" != new1* ]] || export DEXGYM_SENSING_NOISE=1 DEXGYM_GT_OBJECT_DELAY=2,8,1
# REAL=1 (chris, 2026-12-23): the errors met in the three real runs, on top of DISTURB=mid.
# measured there -> trained: fingers follow 40 ms later than in the lab -> lag 10-60 ms; standing finger error 0.017 rad rms, 0.039 max -> +-0.035;
# single poses 6-21 deg off about the long axis in 4 % of the pictures -> jumps of 10 deg in 4 %, slow error 5 deg; block placed 5-15 mm, 10-12 deg off
# -> starts up to 15 mm, 15 deg; block measured 48.35 x 48.35 x 98.27 mm (chris), nominal 50 x 50 x 100, the tool may read up to 1.6 mm short -> all sizes from 0.5 mm below the measured to the nominal; hand-eye and arm errors, late commands -> the full level.
# GLOVE=0,3 (2026-12-23): mm the gloves add between finger and block on every side; six robot runs replayed in the lab fit at about 2 mm, not at 0.
if [ "${REAL:-0}" = 1 ]; then
  export DEXGYM_FINGER_LAG=0.01,0.06 DEXGYM_FINGER_OFFSET=0.035 DEXGYM_SPIN_ERROR=0.04,10,5 DEXGYM_BLOCK_EDGES=${BLOCK_EDGES:--2.15,0,-2.23,0} DEXGYM_GLOVE_MM=${GLOVE:-} DEXGYM_RESET_RIGID=15,15,0.35,0,$last \
    DEXGYM_ARM_CALIBRATION=3,1.5 DEXGYM_COMMAND_DELAY_PROB=0.45 DEXGYM_COMMAND_DELAY_MAX=3
  hits=(--reset-object-noise 12 15 0.5 --object-kicks 0.01 0.1 1.5); fi
# GAPS=1 (chris, 2026-12-24): the measured and suspected differences of the real hands on top of REAL=1, see gaps.sh.
[ "${GAPS:-0}" != 1 ] || source "$here/gaps.sh"
[ "${LEAN:-0}" != 1 ] || hits=(--reset-object-noise 12 15 0.5)  # no kicks
start=(); [ "${WARM:-none}" = none ] || { start=(--warm-start "$WARM"); export DEXGYM_WM_ONLY_UNTIL=${WM_ONLY_UNTIL:-0}; }
[ -z "${STAGES:-}" ] || export DEXGYM_STAGES="$STAGES"
# BANK=file BANK_PROB=p: other start states than the hand-placed ones, e.g. hard_bank.py's (hand-placed plus late states of simulated runs that fell behind).
bank=${BANK:-$PWD/$ART/banks/train_a.npz}; [ -z "${BANK:-}" ] || test -s "$bank"
[ ! -e "$bank" ] || export DEXGYM_RESET_BANK=$bank DEXGYM_RESET_BANK_PROB=${BANK_PROB:-0.2}
export DEXGYM_CAPTURE_ARENA_GB=${ARENA_GB:-24} DEXGYM_LIGHT_CKPT=1 DEXGYM_LIGHT_LEARNER_EVERY=1000 DEXGYM_WM_WARMUP_ITERS=250
args=(--finger-contact-weight 0.09 --finger-contact-min 3 --finger-contact-threshold-mm 10
 --rotation-recovery 0.20 45 --position-precision 0.15 10 --rotation-precision 0.30 20 --smoothness-scale 12000
 --action-ema-alpha 0.3 --wrist-ema-alpha 0.2 --tf32-matmul --wm-cuda-graph --wm-small-matmul
 --adaptive-reset-fraction 0.5 --object-smoothness 0.25 1.0 0.03 --robustness-ramp ${RAMP:-500 4000} --arm-ramp ${ARM_RAMP:-1500 4000}
 --abd-penalty 1.0 --training-rotation-termination-deg ${ROT_LIMIT:-45} --cube1-contact-transfer --cube1-start-jitter 4 3 0.8
 --static-starts 0.5 "${hits[@]}" --recovery-seconds 1e9)
{ echo "WARM=${WARM:-none} END=$end"; env | grep ^DEXGYM_ | sort; printf '%s\n' "${args[*]} $*"; } > "$out.args"
# ENTRY=file.py: a script that starts like the training and does something else, e.g. ../speedup/check_speedup.py.
if [ -n "${ENTRY:-}" ]; then entry=("$ENTRY"); else entry=(-m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train); fi
exec bash scripts/supermimic/host.sh "${entry[@]}" --object cube1 \
  --library "$LIBRARY" --clip "$CLIP" --qualification "$Q" --output "$out" --iterations "$end" --evaluation-interval 1000 \
  --external-evaluation --wm-updates ${WM_UPDATES:-10} --wm-batch ${WM_BATCH:-2048} \
  --horizon ${HORIZON:-32} --num-envs ${ENVS:-12288} --buffer-steps ${BUFFER:-1000} "${start[@]}" "${args[@]}" "$@"
