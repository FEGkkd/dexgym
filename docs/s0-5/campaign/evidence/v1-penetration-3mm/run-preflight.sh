set -eu
R='/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e/runs/S05-V1-B54-Generalist-4096Env-8000Iter'
Q='/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e/runs/TASK-REDESIGN-DCR012-01'
C="$R/contact-depth-3mm"
PF="$C/preflight-3mm"
cd "$C/dexgym"
export PYTHONPATH="$C/dexgym/source:$Q/warp-module" CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=/home/ubuntu/miniconda3/envs/manus_wuji_real/bin/python
D=dexgym.tasks.direct.wholebody_s05.v2
ARGS=(--max-penetration-mm 3 --model source/dexgym/assets/marvin_wuji/hand2_2/generated/dual_arm_marvin.xml --catalog "$R/frame-catalog/train" --library "$C/s05-geometry-bounded.so")
"$P" -u -m "$D.formal_c0_comparison" "${ARGS[@]}" --checkpoints "$R/train-v1/wm_1101_review.pt" --output "$C/c0-paired-3mm.json"
"$P" -u -m "$D.formal_c0_static" "${ARGS[@]}" --checkpoint "$R/train-v1/wm_1101_review.pt" --dynamic-trace "$C/c0-paired-3mm.npz" --output "$C/c0-static-3mm.json"
"$P" -u -m "$D.formal_c0_watchdog" "${ARGS[@]}" --checkpoint "$R/train-v1/wm_1101_review.pt" --output "$C/watchdog-bounded-original-imagination.json"
"$P" -u -m "$D.formal_parity" "${ARGS[@]}" --output "$PF/paired-cpu-warp.json"
for n in 64 256 1024 2048 4096; do
  "$P" -u -m "$D.formal_preflight" "${ARGS[@]}" --device cuda:0 --envs "$n" --ticks 4 --output "$PF/exact-$n.json"
done
"$P" -u -m "$D.formal_train" "${ARGS[@]}" --probe --envs 4096 --fixed-target-fraction .4 --output "$PF/optimizer-probe"
"$P" -u -m "$D.formal_preflight_receipt" --max-penetration-mm 3 --catalog "$R/frame-catalog" --capacity-dir "$PF" \
 --optimizer "$PF/optimizer-probe/optimizer_probe.json" --paired "$PF/paired-cpu-warp.json" --output "$PF/receipt.json"
