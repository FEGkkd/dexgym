# comparison branch new1_s from 36000 on: 32 runs each of real, fixed, fixed with 2 x and with 3 x the finger friction; at 38000 and 41000 also the 64 runs with the correction code
cd /DATA/dexgym/wristobs; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy; P=/DATA/dexgym/venv/bin/python; r=new1_s
for it in $(seq 36000 1000 41000); do
  while [ ! -s code/artifacts/cube_new1/runs/$r/checkpoint_$it.pt ]; do sleep 15; done
  env RUN=$r ITER=$it GROUPS=real,fixed bash $D/gap_closed.sh s_${r}_$it 8; for g in 2 3; do env GRIP=$g RUN=$r ITER=$it GROUPS=fixed bash $D/gap_closed.sh sg${g}_${r}_$it 8; done
  { echo "$r $it"; $P $D/gap_closed_sum.py s_${r}_$it; for g in 2 3; do echo -n "grip$g "; $P $D/gap_closed_sum.py sg${g}_${r}_$it; done; } >> logs/new1_s.txt 2>&1
  case $it in 38000|41000) bash tmp/conf3.sh conf_s_$it.txt "$r $it";; esac; echo done > logs/new1_s_$it.all
done
