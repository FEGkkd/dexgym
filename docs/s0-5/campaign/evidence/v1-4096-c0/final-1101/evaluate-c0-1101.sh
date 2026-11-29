set -eu
R='/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e/runs/S05-V1-B54-Generalist-4096Env-8000Iter'
Q='/home/ubuntu/dexgym_data/s0-5/campaign/S05-V1-20261127-490770e/runs/TASK-REDESIGN-DCR012-01'
cd "$R/dexgym"
p=$(cat "$R/fixed-target-c0-trial.pid")
deadline=$(($(date +%s)+1400))
while [ -r "/proc/$p/stat" ] && ! grep -q ') Z ' "/proc/$p/stat"; do
 if [ "$(date +%s)" -ge "$deadline" ]; then exit 3; fi
 sleep 2
done
export PYTHONPATH="$R/dexgym/source:$Q/warp-module" CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
P=/home/ubuntu/miniconda3/envs/manus_wuji_real/bin/python
BASE=(--catalog "$R/frame-catalog/train" --model source/dexgym/assets/marvin_wuji/hand2_2/generated/dual_arm_marvin.xml --library "$R/s05-geometry.so")
pt="$R/train-v1/wm_1101_review.pt"
test -s "$pt"
"$P" -u -m dexgym.tasks.direct.wholebody_s05.v2.formal_c0_comparison "${BASE[@]}" \
 --output "$R/c0-fixed-heldout-1101.json" --checkpoints "$R/train-v1/wm_0701_review.pt" "$R/train-v1/wm_0901_review.pt" "$pt"
"$P" scripts/s0_5_campaign_dashboard/plot_c0.py --metrics "$R/train-v1/metrics.jsonl" \
 --comparison "$R/c0-fixed-heldout-1101.json" --output "$R/c0-fixed-heldout-1101.png" --velocity-trial-after 701
"$P" -u -m dexgym.tasks.direct.wholebody_s05.v2.formal_c0_static "${BASE[@]}" \
 --output "$R/c0-heldout-static-1101.json" --checkpoint "$pt" --dynamic-trace "$R/c0-fixed-heldout-1101.npz"
"$P" -u -m dexgym.tasks.direct.wholebody_s05.v2.formal_c0_sensitivity "${BASE[@]}" \
 --output "$R/c0-heldout-action-sustained-1101.json" --checkpoint "$pt" --pulse-ticks 8
"$P" -u -m dexgym.tasks.direct.wholebody_s05.v2.formal_c0_watchdog "${BASE[@]}" \
 --output "$R/c0-watchdog-1101.json" --checkpoint "$pt"
"$P" -u -m dexgym.tasks.direct.wholebody_s05.v2.formal_c0_watchdog "${BASE[@]}" \
 --output "$R/c0-watchdog-sampled-admission-1101.json" --checkpoint "$pt" --sampled-imagination-admission
