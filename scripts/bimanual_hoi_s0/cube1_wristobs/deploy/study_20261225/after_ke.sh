cd /DATA/dexgym/wristobs/tmp/m2/c; export PYTHONPATH=/DATA/dexgym/wristobs/tmp/ruler; PY="/DATA/dexgym/venv/bin/python -W ignore"
while pgrep -f "eki3.sh k[e] 512" >/dev/null; do sleep 1; done; H=$(ls -t ke?_hands.npz | head -1); H=${H%_hands.npz}; echo hands $H
$PY ../../ruler/holdout.py $H hke 384
$PY - $H <<"P"
import json,sys
P="x_41000 g_21000 m_28000 r_32000 zr_33000 z_40000 u_41000 v_40000 pa_44300 pb_44300 va_45600 fb_43000 fa_43000 fa_44000 fc_45000 fc_46000 fc_47000 fc_48000 fc_49000".split()
json.dump({"m":208,"seed":400,"hands":sys.argv[1]+"_hands.npz","start":[0,6,0,8],"groups":[{"name":p,"nets":[[0,p]]} for p in P]},open("abl2.json","w"))
P
X="DEXGYM_SKIN_RANGE=0.1,3,0.9,1 DEXGYM_GLOVE_MM=0,3.5"
(XV="$X" ARENA=30 CARD=0 bash croll4.sh hke_raw; echo raw done) & sleep 3; (XV="$X" ARENA=44 CARD=0 bash croll4.sh abl2; echo abl done); wait; echo all done
cd /DATA/dexgym/wristobs; until [ "$(nvidia-smi -i 0 --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 500 ]; do sleep 1; done; date +%T; exec bash start_base.sh new1_k1 0
