# the same tests as watch_l.sh for new1_m, every 1000 iterations from 25000 to 41000; the test of new1_l at 24000 comes first
cd /DATA/dexgym/wristobs; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy
while [ ! -e logs/gapl_24000.done ]; do sleep 10; done; for p in $(pgrep -f "^bash watch_l.s[h]"); do pkill -P $p; kill $p; done
for it in $(seq 25000 1000 41000); do
  RUN=new1_m ITER=$it bash $D/gap_closed.sh gapl_$it 4; echo "new1_m $it"; /DATA/dexgym/venv/bin/python $D/gap_closed_sum.py gapl_$it
done
