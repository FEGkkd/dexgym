# single factors in MuJoCo, 16 robots each (seeds 52-55), s39000 and the joined policy
cd /DATA/dexgym/wristobs/tmp/m2/a; D=artifacts/cube_new1/deploy/new1_; S=${D}s_39000_low.npz; H=${D}h1_41000_low.npz; T=$1; shift; A=()
for x in "$@"; do n=${x%%=*}; j=${x#*=}; A+=("s39_$n={\"bundle\":\"$S\"$j}" "h1_$n={\"bundle\":\"$H\"$j}"); done
bash sim_a.sh $T 1 52 4 /DATA/dexgym/wristobs/tmp/sink/cases.py "${A[@]}"
