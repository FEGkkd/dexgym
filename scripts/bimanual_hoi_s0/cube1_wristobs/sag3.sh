cd /DATA/dexgym/wristobs; D=code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy; while [ ! -e logs/sag2.done ]; do sleep 2; done; rm -f logs/sag3.done; U='"until":440,"skin":[0.1,3]'
run(){ env BAND_DEG=11.46 SEED0=24 GRIP=${3:-1} RUN=new1_s ITER=39000 GROUPS=corr EXTRA="$2" bash $D/gap_closed.sh sag_$1 4; }
n(){ python3 -c "import json; print(json.dumps({f'{h}_finger{k}_':[m,0] for h,m in (('l',$1),('r',$2)) for k in range(1,6)}))"; }
run lstick "{$U,\"by_name\":$(n 1.2 .4)}"; run rstick "{$U,\"by_name\":$(n .4 1.2)}"; run lstickhvy "{$U,\"grams\":140,\"by_name\":$(n 1.2 .4)}"; echo done > logs/sag3.done
