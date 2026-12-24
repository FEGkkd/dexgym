cd /DATA/dexgym/wristobs/tmp/m2/c; until grep -q "all done" ../../../logs/after_kc.log; do sleep 1; done
XV="DEXGYM_SKIN_RANGE=0.1,3,0.9,1 DEXGYM_GLOVE_MM=0,3" ARENA=44 CARD=0 bash croll4.sh abl1; echo abl done
