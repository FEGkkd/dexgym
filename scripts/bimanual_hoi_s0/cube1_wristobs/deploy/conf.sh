# conf.sh OUT "RUN ITER" ...: 64 runs (two times 32 other robots) with the real correction code, normal and doubled friction, for each policy
cd /DATA/dexgym/wristobs; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy; P=/DATA/dexgym/venv/bin/python; O=logs/$1; shift; rm -f $O
for x in "$@"; do set -- $x; for z in 8 16; do for g in 1 2; do T=conf_$1_$2_x${g}_$z; env SEED0=$z GRIP=$g RUN=$1 ITER=$2 GROUPS=corr bash $D/gap_closed.sh $T 8; echo "$1 $2 x$g seeds from $z: $($P $D/gap_closed_sum.py $T | cut -c1-130)" >> $O; done; done; done; echo done >> $O
