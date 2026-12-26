#!/usr/bin/env bash
# One training run with the settings of RUN (default new1_k1, from zero) on this 5090 workstation, for speed comparisons.
# Frozen whenever the robot platform is used (guard.sh).  Output: artifacts/cube_new1/speed/NAME (not committed); refuses an existing NAME.
# usage: [RUN=new1_k1] [ENVS=8192] [WM_UPDATES=10] [WM_BATCH=2048] [HORIZON=32] [BUFFER=1000] [SEED=49] [EVERY=1000] [ENTRY=other.py] [DEXGYM_...=...] \
#        train_local.sh NAME END_ITER [extra v1g_train args]
set -euo pipefail
name=$1 end=$2; shift 2
changes=$(env | grep '^DEXGYM_' || true)
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
while IFS= read -r line; do [ -z "$line" ] || export "$line"; done <<< "$changes"  # what the caller sets wins over the run's settings
out=$PWD/$ART/speed/$name; [ ! -e "$out" ] || { echo "exists: $out"; exit 3; }; mkdir -p "$out"
export DEXGYM_SCRATCH_ROOT=/dev/shm DEXGYM_REPLAY_SCRATCH=/dev/shm/dexgym_speedup.$name DEXGYM_REPLAY_DEVICE=${DEXGYM_REPLAY_DEVICE:-cpu}
export DEXGYM_PHYSICS_RUNTIME_OVERLAY=${OVERLAY:-/dev/shm/dexgym-v1f-seed49-runtime312} DEXGYM_LIGHT_CKPT=1 DEXGYM_LIGHT_LEARNER_EVERY=${LEARNER_EVERY:-0}
export DEXGYM_WM_WARMUP_ITERS=${DEXGYM_WM_WARMUP_ITERS:-250} PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:False}
mkdir -p "$DEXGYM_REPLAY_SCRATCH"
read -r -a args <<< "$(tail -n 1 "$ART/runs/$RUN.args")"
entry=(-m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train); [ -z "${ENTRY:-}" ] || entry=("$ENTRY")
{ echo "END=$end ENVS=${ENVS:-8192} WM_UPDATES=${WM_UPDATES:-10} WM_BATCH=${WM_BATCH:-2048} HORIZON=${HORIZON:-32} BUFFER=${BUFFER:-1000} SEED=${SEED:-49}"
  env | grep '^DEXGYM_' | sort; printf '%s\n' "${args[*]} $*"; } > "$out.args"
scripts/bimanual_hoi_s0/speedup/guard.sh bash scripts/supermimic/host.sh "${entry[@]}" --object cube1 \
  --library "$LIBRARY" --clip "$CLIP" --qualification "$Q" --output "$out/run" --iterations "$end" --evaluation-interval "${EVERY:-1000}" \
  --external-evaluation --wm-updates "${WM_UPDATES:-10}" --wm-batch "${WM_BATCH:-2048}" --horizon "${HORIZON:-32}" \
  --num-envs "${ENVS:-8192}" --buffer-steps "${BUFFER:-1000}" --seed "${SEED:-49}" "${args[@]}" "$@" > "$out/log" 2>&1 && code=0 || code=$?
rm -rf "$DEXGYM_REPLAY_SCRATCH"; echo "$name ended $code $(date +%T)"; exit $code
