set -eu
R='/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e/runs/S05-V1-B54-Generalist-4096Env-8000Iter'
Q='/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e/runs/TASK-REDESIGN-DCR012-01'
cd "$R/dexgym"
export PYTHONPATH="$R/dexgym/source:$Q/warp-module" CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec /home/ubuntu/miniconda3/envs/manus_wuji_real/bin/python -u -m dexgym.tasks.direct.wholebody_s05.v2.formal_train \
 --model source/dexgym/assets/marvin_wuji/hand2_2/generated/dual_arm_marvin.xml \
 --catalog "$R/frame-catalog/train" --validation "$R/frame-catalog/validation" \
 --library "$R/s05-geometry.so" --preflight-receipt "$R/formal-preflight-receipt.json" \
 --envs 4096 --workers 8 --output "$R/train-v1" --dashboard "$R/dashboard" --wm-review "$R/world-model-review.json" --resume "$R/train-v1/wm_0901_review.pt" --wm-only-through 1100 --wm-velocity-weight 1.5 --fixed-target-fraction .4
