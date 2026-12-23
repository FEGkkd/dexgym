# the same 16 runs as watch_l.sh for new1_m, every 1000 iterations to 41000
cd /DATA/dexgym/wristobs; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy
for it in $(seq 32000 1000 41000); do
  RUN=new1_m ITER=$it GROUPS=six bash $D/gap_closed.sh gapl_$it 4; echo "new1_m $it"; /DATA/dexgym/venv/bin/python $D/gap_closed_sum.py gapl_$it
done
