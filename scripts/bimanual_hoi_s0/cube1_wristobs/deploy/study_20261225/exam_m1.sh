# exam_m1.sh RUN ITER [NAME]: the exams of one network on the slowed clip
cd /DATA/dexgym/wristobs; R=$1; F=$(printf %05d $2); N=${3:-${R}_$F}; T=ex_s_${R}_$F
python3 -c "import json; json.dump({\"m\":256,\"seed\":400,\"hands\":\"ke3_hands.npz\",\"start\":[0,6,0,8],\"groups\":[{\"name\":\"$N\",\"nets\":[[0,\"${R}_$F\"]]}]},open(\"tmp/m2/c/$T.json\",\"w\"))"
bash tmp/slowexp.sh $R $2 $N > logs/exp_$N.log 2>&1
(cd tmp/m2/c; NEED=6500 XV="DEXGYM_FINGER_ROOM=2 DEXGYM_SKIN_RANGE=0.1,3,0.9,1 DEXGYM_GLOVE_MM=0,3.5" ARENA=2.5 CARD=0 bash croll4s.sh $T); echo "$(date +%H:%M) gpu $(grep "| lost" tmp/m2/c/$T.log | cut -c1-170)"
echo "$(date +%H:%M) mjs $(bash tmp/ruler/mjexam2.sh mjs 47 $N)"; echo "$(date +%H:%M) mjw $(bash tmp/ruler/mjexam2.sh mjw 64 $N)"
echo "$(date +%H:%M) arm $(cd tmp/m2; OPENBLAS_NUM_THREADS=1 /DATA/dexgym/venv/bin/python -W ignore armexam.py $N)"
echo "$(date +%H:%M) track"; (cd tmp/m2; OPENBLAS_NUM_THREADS=1 nice -n 5 /DATA/dexgym/venv/bin/python -W ignore track.py my_mjs_$N/$N my_mjw_$N/$N)
