# cand.sh TAG RUN ITER: the three standard tests of one policy
cd /DATA/dexgym/wristobs; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy; P=/DATA/dexgym/venv/bin/python
env RUN=$2 ITER=$3 GROUPS=real,fixed bash $D/gap_closed.sh c_$1 8; env GRIP=2 RUN=$2 ITER=$3 GROUPS=fixed bash $D/gap_closed.sh cg_$1 8
{ echo "$1 $2 $3"; $P $D/gap_closed_sum.py c_$1; echo -n "grip "; $P $D/gap_closed_sum.py cg_$1; } | tee -a logs/cand.txt | cut -c1-110
