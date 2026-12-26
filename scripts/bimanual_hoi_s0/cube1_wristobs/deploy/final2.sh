# candidates new1_s@39000 and @36000 (11.5 deg finger band through the robot code) against the installed policy on 64 robots none of them was chosen with; keeps results that are already there
cd /DATA/dexgym/wristobs; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy; P=/DATA/dexgym/venv/bin/python; O=logs/final.txt; rm -f $O
one(){ T=fin_$1_x$5_$6; [ -s code/artifacts/cube_new1/sim2sim/$T/stick.json ] || env $4 SEED0=$6 GRIP=$5 RUN=$2 ITER=$3 GROUPS=corr bash $D/gap_closed.sh $T 8; echo "$2 $3 $4 x$5 seeds $6: $($P $D/gap_closed_sum.py $T | cut -c1-150)" >> $O; }
for g in 1 2 3; do for z in 24 32; do one c39 new1_s 39000 BAND_DEG=11.46 $g $z; one i new1_m 28000 NOBAND=1 $g $z; done; done
for g in 1 2 3; do for z in 24 32; do one c new1_s 36000 BAND_DEG=11.46 $g $z; done; done; echo done >> $O
