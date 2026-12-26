# new1_u from 40000 on, as installed on the robot (measured corrections, 11.5 deg finger band): the same robots as new1_s@39000 (seeds 24-39: x2 50/64, x3 26/64; seeds 24-31: x1 27/32)
cd /DATA/dexgym/wristobs; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy; P=/DATA/dexgym/venv/bin/python; r=${RUN:-new1_u}
for it in $(seq 40000 1000 49000); do
  while [ ! -s code/artifacts/cube_new1/runs/$r/checkpoint_$it.pt ]; do sleep 15; done; T=""
  for x in "3 24" "3 32" "2 24" "2 32" "1 24"; do set -- $x; t=u_${r}_${it}_x$1_$2; env LITTLE=0.06,15 EXTRA="{\"skin\":[0.1,3]}" BAND_DEG=11.46 SEED0=$2 GRIP=$1 RUN=$r ITER=$it GROUPS=corr bash $D/gap_closed.sh $t 8; T="$T $t"; done
  { echo "$r $it"; $P tmp/stalls.py $T; } >> logs/new1_u.txt 2>&1; echo done > logs/new1_u_$it.all
done
