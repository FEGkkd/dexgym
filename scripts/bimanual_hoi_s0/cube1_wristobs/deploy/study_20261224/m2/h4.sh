# h4 = 39000 until 3.5 s, then x41000 (helper b, h2_175.npz): the same exam robots
W=/DATA/dexgym/wristobs/tmp/why/whysim.sh; D=artifacts/cube_new1/deploy
for g in 0.7 1; do for s in 32 40; do bash $W m2h4_x${g}_$s $D/new1_h1_41000_low.npz 714 $g $s 8 "h4={\"bundle\":\"../tmp/m2/b/h2_175.npz\"}"; done; done
echo done > /DATA/dexgym/wristobs/tmp/m2/d/h4.done
