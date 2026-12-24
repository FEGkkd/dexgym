# single networks flying the whole way (no join) on the exam robots of h1: v42000, and the two running trainings at 43000
echo 1000 > /proc/self/oom_score_adj; cd /DATA/dexgym/wristobs; D=artifacts/cube_new1/deploy
for z in 32 40; do for g in 0.7 1; do MAXJ=10 bash tmp/why/whysim.sh single43_x${g}_$z $D/new1_h1_41000_low.npz 714 $g $z 8 "v42={\"bundle\":\"$D/new1_v_42000_low.npz\"}" "pa={\"bundle\":\"$D/new1_pa_43000_low.npz\"}" "pb={\"bundle\":\"$D/new1_pb_43000_low.npz\"}"; done; done
echo done > logs/single43.all
