# the two-arm exam with the controller smoothing its joint command more (10 Hz today): finishing and arm margin
cd /DATA/dexgym/wristobs; rm -f logs/lp.done
for LP in 4 2.5; do for p in k6_20000 fc_46000 v_42000; do echo "$(date +%H:%M) smoothing $LP Hz $(bash tmp/ruler/mjexam_lp.sh $LP mjs 47 $p)"; (cd tmp/m2; OPENBLAS_NUM_THREADS=1 /DATA/dexgym/venv/bin/python -W ignore armexam.py "my_mjslp${LP}_*/$p" | cut -c1-260); done; done; touch logs/lp.done
