# exam of the installed kind (seeds 32-39, then 40-47) for the joined candidates h2 (39000 then v42000) and h3 (z40000 then v42000); h1 also on the second seeds
W=/DATA/dexgym/wristobs/tmp/why/whysim.sh; O=../tmp/m2/c; D=artifacts/cube_new1/deploy
for g in 0.7 1; do bash $W m2h23_x${g}_32 $D/new1_h1_41000_low.npz 714 $g 32 8 "h2={\"bundle\":\"$O/new1_h2_42000_low.npz\"}" "h3={\"bundle\":\"$O/new1_h3_42000_low.npz\"}"; done
echo half > /DATA/dexgym/wristobs/tmp/m2/d/h23.half
for g in 0.7 1; do bash $W m2h123_x${g}_40 $D/new1_h1_41000_low.npz 714 $g 40 8 "h1={}" "h2={\"bundle\":\"$O/new1_h2_42000_low.npz\"}" "h3={\"bundle\":\"$O/new1_h3_42000_low.npz\"}"; done
echo done > /DATA/dexgym/wristobs/tmp/m2/d/h23.done
