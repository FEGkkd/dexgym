# the same tests as watch_l.sh for new1_m, every 1000 iterations from 24000 to 41000 (tags gapm_ITER)
cd /DATA/dexgym/wristobs; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy
for it in $(seq 24000 1000 41000); do
  RUN=new1_m ITER=$it bash $D/gap_closed.sh gapm_$it 4; echo "new1_m $it"; /DATA/dexgym/venv/bin/python $D/gap_closed_sum.py gapm_$it
done
