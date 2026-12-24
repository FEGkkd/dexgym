# does the resistance of the soft glove pads against twisting on the finger tip (missing in the simulation: point contacts) keep the block from turning when the policies of the robot runs fly themselves?
cd /DATA/dexgym/wristobs; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy; P=/DATA/dexgym/venv/bin/python
t() { env EXTRA="$2" GRIP=$1 RUN=$3 ITER=$4 GROUPS=meas timeout 400 bash $D/gap_closed.sh $5 8 > logs/$5.log 2>&1; echo "$3 $4 x$1 $2 $($P $D/gap_closed_sum.py $5 | cut -c1-290)" >> logs/tors.txt; }
rm -f logs/tors.txt; t 1 '{"tors":0.004}' new1_f 19000 to_a; t 1 '{"tors":0.008}' new1_f 19000 to_b; t 1 '{"tors":[0.004,0.002]}' new1_f 19000 to_c; t 2 '{"tors":0.004}' new1_f 19000 to_d; t 2 '{"tors":0.008}' new1_f 19000 to_e
$P tmp/ring2.py to_a to_b to_c to_d to_e >> logs/tors.txt; echo done >> logs/tors.txt
