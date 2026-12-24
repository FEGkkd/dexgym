# Night of 2026-12-24 on card 1: after version 1 its two single-change versions, one after the other, each with its exams.
# usage (training machine): nohup setsid bash night_20261224.sh > /DATA/dexgym/take6/logs/night.log 2>&1 &
cd /DATA/dexgym/take6; s=scripts/bimanual_hoi_s0/take6
free_card() { until ! pgrep -f "[o]utput /DATA/dexgym/take6/code/artifacts/cube_take6/runs/" > /dev/null && [ "$(nvidia-smi -i 1 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ]; do sleep 20; done; }
for change in hands reference; do
  free_card; echo "$(date) start $change"
  CHANGE=$change CARD=1 bash code/$s/start_v2.sh take6_v2_$change 10000 > logs/take6_v2_$change.log 2>&1 & job=$!
  until [ -s code/artifacts/cube_take6/runs/take6_v2_$change/manifest.json ] || ! kill -0 $job 2>/dev/null; do sleep 10; done
  case $change in hands) export REF=turn ARCH=B ;; reference) export REF=held ARCH=robot ;; esac
  CARD= nice -n 19 bash code/$s/remote.sh bash $s/watch.sh take6_v2_$change 1000 2000 3000 4000 5000 6000 7000 8000 9000 10000 > logs/watch_v2_$change.log 2>&1
  wait $job; echo "$(date) end $change $?"
done
