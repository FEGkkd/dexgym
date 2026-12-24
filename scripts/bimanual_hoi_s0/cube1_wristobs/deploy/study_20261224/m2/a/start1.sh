cd /DATA/dexgym/wristobs/tmp/m2/a; A=$PWD
mkdir -p g/old_nostopfix; mv g/r_* g/old_nostopfix/ 2>/dev/null; /DATA/dexgym/venv/bin/python mk_roll3.py; grep -c "spec.get('band', 11.46)" roll3.py
ARENA=24 setsid nohup bash roll3.sh 1 $A/g/r 3072 $A/g/b0.json@11 > g/r_b0.log 2>&1 < /dev/null &
ARENA=24 setsid nohup bash roll3.sh 1 $A/g/r 3072 $A/g/w0.json@7 > g/r_w0.log 2>&1 < /dev/null &
sleep 1
