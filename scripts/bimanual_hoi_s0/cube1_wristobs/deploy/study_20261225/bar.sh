# bar.sh: after the fit msl: choose the exam hands (pick_msx.py), then the bar of the fixed exam set: the four policies that ran on the robot
cd /DATA/dexgym/wristobs/tmp; until grep -q "fit done" ../logs/msl.log; do sleep 3; pgrep -f "eki_mjs.s[h] msl" >/dev/null || break; done; date +%T
(cd ruler; OPENBLAS_NUM_THREADS=2 /DATA/dexgym/venv/bin/python -W ignore pick_msx.py 48) || exit 1
bash set5.sh fc_46000 k8_22000 v_42000 k6_20000; echo "bar done"
