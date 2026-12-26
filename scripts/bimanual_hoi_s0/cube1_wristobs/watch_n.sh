# every checkpoint of new1_n: 32 runs of the old robot-aligned test (group real, comparable with new1_m) and 32 of the measured robot with the correction (group fixed, what will be deployed)
cd /DATA/dexgym/wristobs; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy; P=/DATA/dexgym/venv/bin/python
for it in $(seq ${1:?} 1000 41000); do
  while [ ! -s code/artifacts/cube_new1/runs/new1_n/checkpoint_$it.pt ]; do sleep 15; done
  env RUN=new1_n ITER=$it GROUPS=real,fixed bash $D/gap_closed.sh n_new1_n_$it 8; { echo "new1_n $it"; $P $D/gap_closed_sum.py n_new1_n_$it; } >> logs/new1_n.txt 2>&1
done
