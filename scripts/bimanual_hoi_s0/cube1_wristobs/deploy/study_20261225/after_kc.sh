cd /DATA/dexgym/wristobs/tmp/m2/c; export PYTHONPATH=/DATA/dexgym/wristobs/tmp/ruler; PY="/DATA/dexgym/venv/bin/python -W ignore"
while pgrep -f "eki2.sh k[c] 1024" >/dev/null; do sleep 1; done; H=$(ls -t kc?_hands.npz | head -1); H=${H%_hands.npz}; echo hands $H
$PY ../../ruler/valid.py make $H vkc 512; $PY ../../ruler/holdout.py $H hkc 512
X="DEXGYM_SKIN_RANGE=0.1,3,0.9,1 DEXGYM_GLOVE_MM=0,3"
XV="$X" ARENA=40 CARD=0 bash croll4.sh hkc_raw & sleep 4; XV="$X" ARENA=40 CARD=0 bash croll4.sh vkc; wait; echo all done
