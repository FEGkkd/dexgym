cd /DATA/dexgym/wristobs; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy; rm -f logs/sag2.done; U='"until":440,"skin":[0.1,3]'
run(){ env BAND_DEG=11.46 SEED0=24 GRIP=${3:-1} RUN=new1_s ITER=39000 GROUPS=corr EXTRA="$2" bash $D/gap_closed.sh sag_$1 4; }
run g140 "{$U,\"grams\":140}"; run g210 "{$U,\"grams\":210}"; run side "{$U,\"hkp\":[$(python3 -c "print(','.join(['0.8,0.25,0.8,0.8']*10))")]}"; run slip06 "{$U}" 0.6; echo done > logs/sag2.done
