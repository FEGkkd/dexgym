# low_k4.sh: the fixed low-friction and ordinary exams (x0.7 and x1, seeds 32 and 40) for the from-zero candidates, same call as watch_fa.sh
echo 1000 > /proc/self/oom_score_adj; cd /DATA/dexgym/wristobs/tmp/why; D=/DATA/dexgym/wristobs/code/artifacts/cube_new1/deploy
for k in 17000 15000; do B=$D/new1_k4_${k}_low.npz
  for g in 0.7 1; do for z in 32 40; do MAXJ=${MAXJ:-10} bash ./whysim.sh k4_${k}_x${g}_$z $D/new1_h1_41000_low.npz 714 $g $z 8 "k4={\"bundle\":\"$B\"}"; done; done; echo done > ../../logs/k4_$k.low; done
