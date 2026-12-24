# every 1000 iterations of new1_l: 16 runs with every gap at its full range, from the 4 start poses of the robot runs
cd /DATA/dexgym/wristobs; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy
for it in $(seq 22000 1000 31000); do
  RUN=new1_l ITER=$it GROUPS=six bash $D/gap_closed.sh gapl_$it 4; echo "new1_l $it"; /DATA/dexgym/venv/bin/python $D/gap_closed_sum.py gapl_$it
done
