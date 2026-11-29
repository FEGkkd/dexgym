set -eu
R='/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e/runs/S05-V1-B54-Generalist-4096Env-8000Iter'
Q='/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e/runs/TASK-REDESIGN-DCR012-01'
cd "$R/dexgym"
p=$(cat "$R/training-c0-extension.pid")
deadline=$(($(date +%s)+1000))
while [ -r "/proc/$p/stat" ] && ! grep -q ') Z ' "/proc/$p/stat"; do
  if [ "$(date +%s)" -ge "$deadline" ]; then exit 3; fi
  sleep 2
done
export PYTHONPATH="$R/dexgym/source:$Q/warp-module" CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=/home/ubuntu/miniconda3/envs/manus_wuji_real/bin/python
models=("$R/train-v1/wm_0500_review.pt")
if [ -s "$R/train-v1/wm_0701_review.pt" ]; then models+=("$R/train-v1/wm_0701_review.pt"); fi
exec "$P" -u -m dexgym.tasks.direct.wholebody_s05.v2.formal_c0_comparison \
 --catalog "$R/frame-catalog/train" --model source/dexgym/assets/marvin_wuji/hand2_2/generated/dual_arm_marvin.xml \
 --library "$R/s05-geometry.so" --output "$R/c0-fixed-heldout-comparison.json" --checkpoints "${models[@]}"
