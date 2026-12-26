#!/usr/bin/env bash
# Warm start R27@15500 on ground-truth observations with the R27 recipe plus extra flags.
# usage: train.sh NAME END_ITER [extra v1g_train args...]      (resume: RESUME=1 train.sh NAME END_ITER [same args])
#        WARM=checkpoint.pt warm-starts from another checkpoint (a ground-truth one needs no migration)
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
GT=${GT:-1} source "$here/env.sh"
cd "$here/../../.."
name=$1; end=$2; shift 2
out=$PWD/artifacts/cube1_gt/runs/$name
mkdir -p "$(dirname "$out")"
scratch=/dev/shm/cube1gt.$name; mkdir -p "$scratch"; chmod 700 "$scratch"
export DEXGYM_REPLAY_SCRATCH=$scratch
args=(--finger-contact-weight 0.09 --finger-contact-min 3 --finger-contact-threshold-mm 10
 --rotation-recovery 0.20 45 --smoothness-scale 12000 --action-ema-alpha 0.3 --wrist-ema-alpha 0.2
 --tf32-matmul --adaptive-reset-fraction 0.5 --object-smoothness 0.25 1.0 0.03
 --wm-cuda-graph --wm-small-matmul --robustness-ramp 2000 4000 --arm-ramp 3000 5000 --abd-penalty 1.0
 --reset-object-noise 3 3 0.5 --training-rotation-termination-deg 60 --reset-focus 0 100 0.25
 --cube1-contact-transfer --cube1-start-jitter 2 1 0.8)
if [ "${RESUME:-0}" = 1 ]; then start=(--resume latest); else
  test ! -e "$out/manifest.json" || { echo "exists: $out"; exit 3; }
  start=(--warm-start "${WARM:-$R27/checkpoint_15500.pt}"); printf '%s\n' "${args[*]} $*" > "$out.args"; fi
date -Is
exec bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train --object cube1 \
  --library "$LIBRARY" --clip "$CLIP" --qualification "$Q" --output "$out" --iterations "$end" \
  --evaluation-interval 500 --external-evaluation --wm-updates 5 --wm-batch 1024 "${start[@]}" "${args[@]}" "$@"
