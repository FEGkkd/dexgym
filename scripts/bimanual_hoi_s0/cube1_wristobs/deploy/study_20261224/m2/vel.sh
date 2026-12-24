# joined policy on the exam robots with the arm joint speed cap at 28 and 27 % instead of 30 % (more room below the 5 deg tracking limit)
W=/DATA/dexgym/wristobs/tmp/why/whysim.sh
B=artifacts/cube_new1/deploy/new1_h1_41000_low.npz
for g in 0.7 1; do bash $W m2v28_h1_x${g}_32 $B 714 $g 32 8 "v28={\"vel\":28}"; done
for g in 0.7 1; do bash $W m2v26_h1_x${g}_32 $B 714 $g 32 8 "v26={\"vel\":26}"; done
echo done > /DATA/dexgym/wristobs/tmp/m2/d/vel.done
