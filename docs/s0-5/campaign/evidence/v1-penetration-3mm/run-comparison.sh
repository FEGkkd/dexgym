set -eu
R='/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e/runs/S05-V1-B54-Generalist-4096Env-8000Iter'
Q='/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e/runs/TASK-REDESIGN-DCR012-01'
C="$R/contact-depth-3mm"
cd "$C/dexgym"
export PYTHONPATH="$C/dexgym/source:$Q/warp-module" CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=/home/ubuntu/miniconda3/envs/manus_wuji_real/bin/python
MODEL=source/dexgym/assets/marvin_wuji/hand2_2/generated/dual_arm_marvin.xml
"$P" -u -m dexgym.tasks.direct.wholebody_s05.v2.formal_penetration_audit \
 --model "$MODEL" --catalog "$R/frame-catalog/validation" --library "$C/s05-geometry-bounded.so" \
 --checkpoint "$R/train-v1/model_1000.pt" --output "$C/paired-validation.json"
for regime in baseline bounded; do
  extra=()
  if [ "$regime" = bounded ]; then extra=(--max-penetration-mm 3); fi
  "$P" -u -m dexgym.tasks.direct.wholebody_s05.v2.formal_c0_watchdog --sampled-imagination-admission "${extra[@]}" \
   --model "$MODEL" --catalog "$R/frame-catalog/train" --library "$C/s05-geometry-bounded.so" \
   --checkpoint "$R/train-v1/wm_1101_review.pt" --output "$C/watchdog-$regime.json"
done
