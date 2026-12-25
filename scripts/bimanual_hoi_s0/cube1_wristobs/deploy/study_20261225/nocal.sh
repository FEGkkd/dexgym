# nocal.sh: the old exam (x0.7 and x1, seed 32) without its camera calibration error (2 mm, 1.2 deg about the camera = about 9 mm at the block, twice what the robot shows; found wrong for the fitted-hand exam on 12-25)
echo 1000 > /proc/self/oom_score_adj; cd /DATA/dexgym/wristobs/tmp/why; D=/DATA/dexgym/wristobs/code/artifacts/cube_new1/deploy
for k in k5_17000 fc_46000 s_39000 k4_20000 v_42000 k4_15000; do B=$D/new1_${k}_low.npz
  for g in 0.7 1; do MAXJ=${MAXJ:-10} bash ./whysim.sh nc_${k}_x${g}_32 $D/new1_h1_41000_low.npz 714 $g 32 8 "nc={\"bundle\":\"$B\",\"cal_mm\":0,\"cal_deg\":0}"; done; done; echo done > ../../logs/nocal.done
