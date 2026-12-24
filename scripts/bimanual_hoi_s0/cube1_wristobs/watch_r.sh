# every checkpoint of new1_r: 32 runs each of the wide robot-aligned test (real), of the measured robot with the correction (fixed), and of fixed with doubled finger friction (grip, matches the recorded runs better)
cd /DATA/dexgym/wristobs; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy; P=/DATA/dexgym/venv/bin/python
for it in $(seq 30000 1000 41000); do
  while [ ! -s code/artifacts/cube_new1/runs/new1_r/checkpoint_$it.pt ]; do sleep 15; done
  env RUN=new1_r ITER=$it GROUPS=real,fixed bash $D/gap_closed.sh r_new1_r_$it 8; env GRIP=2 RUN=new1_r ITER=$it GROUPS=fixed bash $D/gap_closed.sh rg_new1_r_$it 8
  { echo "new1_r $it"; $P $D/gap_closed_sum.py r_new1_r_$it; echo -n "grip "; $P $D/gap_closed_sum.py rg_new1_r_$it; } >> logs/new1_r.txt 2>&1; echo done > logs/new1_r_$it.all
done
