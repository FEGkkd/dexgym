# new1_s@39000 under the conditions with a 3 mm soft layer and the glove's pull on the little fingers, on the same 32 robots as before, at 1, 2 and 3 x friction
cd /DATA/dexgym/wristobs; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy; export LITTLE=0.06,15 EXTRA='{"skin":[0.1,3]}' BAND_DEG=11.46 RUN=new1_s ITER=39000
for x in "3 24" "2 24" "1 24"; do set -- $x; [ -s code/artifacts/cube_new1/sim2sim/b3_c39_x$1_$2/stick.json ] || env GROUPS=corr SEED0=$2 GRIP=$1 bash $D/gap_closed.sh b3_c39_x$1_$2 8; done; echo done > logs/base3.done
