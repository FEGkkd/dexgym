# eki.sh NAME N ITERS: init (if there is no NAME0_hands.npz) and ITERS updates; every round = v42, s39, x41 for the first 4.6 s with N hands
cd /DATA/dexgym/wristobs/tmp/m2/c; export OPENBLAS_NUM_THREADS=8 PYTHONPATH=/DATA/dexgym/wristobs/tmp/ruler; P="/DATA/dexgym/venv/bin/python -W ignore"; E=../../ruler/eki.py; T=$1; [ -e ${T}0_hands.npz ] || $P $E init ${T}0 $2 1
for i in $(seq 0 $3); do $P -c "
import json; json.dump({'m':$2,'seed':200+$i,'until':int('$UNTIL'),'hands':'${T}${i}_hands.npz','start':[0,6,0,8],'groups':[{'name':'v42','nets':[[0,'v_42000']]},{'name':'s39','nets':[[0,'s_39000']]},{'name':'x41','nets':[[0,'x_41000']]}]},open('${T}$i.json','w'))"
 XV="DEXGYM_SKIN_RANGE=0.1,3,0.9,1 DEXGYM_GLOVE_MM=0,3" ARENA=${ARENA:-48} CARD=0 bash croll4.sh ${T}$i; if [ $i = $3 ]; then $P $E step ${T}$i - $3; else $P $E step ${T}$i ${T}$((i+1)) $3; fi; done
