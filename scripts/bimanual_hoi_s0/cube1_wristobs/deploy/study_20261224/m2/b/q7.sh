for s in 90 94; do
bash brep.sh m2b_h2off_x1_$s artifacts/cube_new1/deploy/new1_h1_41000_low.npz 714 1 $s 4 "h1_off={\"arm\":[3,3,0,-3,-3,0]}" "h2_off={\"arm\":[3,3,0,-3,-3,0],\"bundle\":\"/DATA/dexgym/wristobs/tmp/m2/b/h2_175.npz\"}"; sleep 2
bash brep.sh m2b_h2nom_x1_$s artifacts/cube_new1/deploy/new1_h1_41000_low.npz 714 1 $s 4 "h1={}" "h2={\"bundle\":\"/DATA/dexgym/wristobs/tmp/m2/b/h2_175.npz\"}"; sleep 2
done
