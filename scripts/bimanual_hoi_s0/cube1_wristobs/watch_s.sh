# main line 32000 and every checkpoint of the comparison branch new1_s: 32 runs each of real, fixed, fixed with 2 x and with 3 x the finger friction
cd /DATA/dexgym/wristobs; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy; P=/DATA/dexgym/venv/bin/python
for x in new1_r@32000 $(seq -f "new1_s@%.0f" 33000 1000 41000); do r=${x%@*}; it=${x#*@}
  while [ ! -s code/artifacts/cube_new1/runs/$r/checkpoint_$it.pt ]; do sleep 15; done
  env RUN=$r ITER=$it GROUPS=real,fixed bash $D/gap_closed.sh s_${r}_$it 8; for g in 2 3; do env GRIP=$g RUN=$r ITER=$it GROUPS=fixed bash $D/gap_closed.sh sg${g}_${r}_$it 8; done
  { echo "$r $it"; $P $D/gap_closed_sum.py s_${r}_$it; for g in 2 3; do echo -n "grip$g "; $P $D/gap_closed_sum.py sg${g}_${r}_$it; done; } >> logs/new1_s.txt 2>&1; echo done > logs/new1_s_$it.all
done
