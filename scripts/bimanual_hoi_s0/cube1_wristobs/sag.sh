# what makes the free (left) end of the block sink by 2 cm at 8.4 s, as in both robot runs of 2026-12-24: 16 closed-loop runs of new1_s@39000 to 9.4 s per setting
cd /DATA/dexgym/wristobs; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy; rm -f logs/sag.done
run(){ env BAND_DEG=11.46 SEED0=24 GRIP=${3:-1} RUN=new1_s ITER=39000 GROUPS=corr EXTRA="$2" bash $D/gap_closed.sh sag_$1 4; }
run skin3 '{"until":470,"skin":[0.1,3]}'; run g140 '{"until":470,"skin":[0.1,3],"grams":140}'; run g210 '{"until":470,"skin":[0.1,3],"grams":210}'
run weak '{"until":470,"skin":[0.1,3],"hkp":0.35}'; run slip '{"until":470,"skin":[0.1,3]}' 0.6; run g140x2 '{"until":470,"skin":[0.1,3],"grams":140}' 2; echo done > logs/sag.done
