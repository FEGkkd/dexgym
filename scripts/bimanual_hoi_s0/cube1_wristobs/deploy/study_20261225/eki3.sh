# eki3.sh NAME N ITERS: the whole clip, v42, s39 and the joined h1, from NAME0_hands.npz on (made from an earlier ensemble), beside a running training
cd /DATA/dexgym/wristobs/tmp/m2/c; export NW=46 OPENBLAS_NUM_THREADS=4 PYTHONPATH=/DATA/dexgym/wristobs/tmp/ruler; P="/DATA/dexgym/venv/bin/python -W ignore"; E=../../ruler/eki.py; T=$1
for i in $(seq 0 $3); do $P -c "
import json; json.dump({\"m\":$2,\"seed\":300+$i,\"hands\":\"${T}${i}_hands.npz\",\"start\":[0,6,0,8],\"groups\":[{\"name\":\"v42\",\"nets\":[[0,\"v_42000\"]]},{\"name\":\"s39\",\"nets\":[[0,\"s_39000\"]]},{\"name\":\"h1\",\"nets\":[[0,\"s_39000\"],[290,\"x_41000\"]]}]},open(\"${T}$i.json\",\"w\"))"
 XV="DEXGYM_SKIN_RANGE=0.1,3,0.9,1 DEXGYM_GLOVE_MM=0,3" ARENA=${ARENA:-12} CARD=0 bash croll4.sh ${T}$i; grep "| lost" ${T}$i.log | cut -c1-150; if [ $i = $3 ]; then $P $E step ${T}$i - $3; else $P $E step ${T}$i ${T}$((i+1)) $3; fi; done
