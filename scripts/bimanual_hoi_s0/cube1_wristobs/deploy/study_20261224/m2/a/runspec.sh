# runspec.sh TAG SPEC.json SEED0 NSEEDS [SCALE]
cd /DATA/dexgym/wristobs/tmp/m2/a; mapfile -t V < <(/DATA/dexgym/venv/bin/python mjspec.py $2 $1 $5); bash sim_a.sh mm_$1_$3 1 $3 $4 /DATA/dexgym/wristobs/tmp/sink/cases.py "${V[@]}"
