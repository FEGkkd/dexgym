#!/usr/bin/env bash
# On the training machine: seconds per iteration of RUN (default new1_k1) with the original and with the compiled policy update and collection.
# Two short runs one after the other (20 world-model-only iterations, then 100 with policy updates; the first also compiles, 5-10 min).
# Needs the whole card. Writes only below /DATA/dexgym/speedup.  usage: CARD=1 remote_time.sh TAG [fused] [policy] [original]
# (policy: only the policy update compiled)
set -uo pipefail
export SPEEDUP=/DATA/dexgym/speedup DEXGYM_ROOT=/DATA/dexgym; mkdir -p $SPEEDUP/{tmp,scratch,cache,times}; cd $SPEEDUP/code
tag=$1; shift; [ $# -gt 0 ] || set -- fused original
source scripts/bimanual_hoi_s0/remote/activate.sh
export TRAJ=new1 RUN=${RUN:-new1_k1} CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${CARD:?which card}
while IFS= read -r line; do case "$line" in *SCRATCH*|*RESET_BANK=*) ;; DEXGYM_*) export "$line" ;; esac; done < artifacts/cube_new1/runs/$RUN.args
source scripts/bimanual_hoi_s0/cube1_wristobs/env.sh
while IFS= read -r line; do case "$line" in *SCRATCH*|*RESET_BANK=*) ;; DEXGYM_*) export "$line" ;; esac; done < artifacts/cube_new1/runs/$RUN.args
export DEXGYM_SCRATCH_ROOT=$SPEEDUP/scratch TMPDIR=$SPEEDUP/tmp XDG_CACHE_HOME=$SPEEDUP/cache WARP_CACHE_PATH=$SPEEDUP/cache/warp CUDA_CACHE_PATH=$SPEEDUP/cache/cuda \
  MPLCONFIGDIR=$SPEEDUP/cache/mpl TORCHINDUCTOR_CACHE_DIR=$SPEEDUP/cache/inductor TRITON_CACHE_DIR=$SPEEDUP/cache/triton GIT_CONFIG_VALUE_0=$SPEEDUP/code
export DEXGYM_RESET_BANK=$PWD/artifacts/cube_new1/banks/train_a.npz DEXGYM_WM_WARMUP_ITERS=20 DEXGYM_LIGHT_CKPT=1 DEXGYM_LIGHT_LEARNER_EVERY=0 DEXGYM_WM_BREAKDOWN=1
read -r -a args <<< "$(tail -n 1 artifacts/cube_new1/runs/$RUN.args)"
for version in "$@"; do
  export DEXGYM_FUSED_IMAGINATION=$([ "$version" = original ] && echo 0 || echo 1) DEXGYM_FUSED_STEP=$([ "$version" = fused ] && echo 1 || echo 0)
  export DEXGYM_REPLAY_SCRATCH=$SPEEDUP/scratch/$tag.$version; mkdir -p "$DEXGYM_REPLAY_SCRATCH"; out=$SPEEDUP/times/$tag.$version
  [ ! -e "$out" ] || { echo "exists $out"; exit 3; }; mkdir -p "$out"; echo "$version starts $(date +%T)"
  bash scripts/supermimic/host.sh -m dexgym.tasks.direct.bimanual_hoi_s0.supermimic.v1g_train --object cube1 --library "$LIBRARY" --clip "$CLIP" \
    --qualification "$Q" --output "$out/run" --iterations 17000 --stop-after 120 --evaluation-interval 1000 --external-evaluation --wm-updates 10 --wm-batch 2048 \
    --horizon 32 --num-envs "${ENVS:-12288}" --buffer-steps "${BUFFER:-1000}" --seed 49 "${args[@]}" > "$out/log" 2>&1
  echo "$version ended $? $(date +%T)"; rm -rf "$DEXGYM_REPLAY_SCRATCH"
  python3 -I - "$out/run/training_metrics.jsonl" "$version" <<'P'
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1])]
rows = [r for r in rows if r["iteration"] > 40 and "actor_seconds" in (r.get("policy") or {})]
middle = lambda f: sorted(map(f, rows))[len(rows) // 2]
print(sys.argv[2], len(rows), "iterations, median s:", {k: round(middle(f), 3) for k, f in dict(iteration=lambda r: r["iteration_seconds"],
      collection=lambda r: r["collection_seconds"], world_model=lambda r: r["wm_seconds"], actor=lambda r: r["policy"]["actor_seconds"],
      critic=lambda r: r["policy"]["critic_seconds"]).items()})
P
done
