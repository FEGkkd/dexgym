set -eu
R='/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e/runs/S05-V1-B54-Generalist-4096Env-8000Iter'
Q='/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e/runs/TASK-REDESIGN-DCR012-01'
cd "$R/dexgym"
p=$(cat "$R/evaluate-c0-0901.pid")
deadline=$(($(date +%s)+1100))
while [ -r "/proc/$p/stat" ] && ! grep -q ') Z ' "/proc/$p/stat"; do
 if [ "$(date +%s)" -ge "$deadline" ]; then exit 3; fi
 sleep 2
done
export PYTHONPATH="$R/dexgym/source:$Q/warp-module" CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=/home/ubuntu/miniconda3/envs/manus_wuji_real/bin/python
pt="$R/train-v1/wm_0901_review.pt"
test -s "$pt"
exec "$P" -u -m dexgym.tasks.direct.wholebody_s05.v2.formal_c0_watchdog \
 --catalog "$R/frame-catalog/train" --model source/dexgym/assets/marvin_wuji/hand2_2/generated/dual_arm_marvin.xml \
 --library "$R/s05-geometry.so" --checkpoint "$pt" --output "$R/c0-watchdog-0901.json"
