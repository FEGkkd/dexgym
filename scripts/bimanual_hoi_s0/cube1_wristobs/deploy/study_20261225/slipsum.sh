cd /DATA/dexgym/wristobs/tmp/m2; export OPENBLAS_NUM_THREADS=1 NOISE=0.63,1.3; P="nice -n 5 /DATA/dexgym/venv/bin/python -W ignore"; G=$1; shift
/DATA/dexgym/venv/bin/python - $G <<"E2"
import glob,json,sys,collections,os
c=collections.OrderedDict()
for f in sorted(glob.glob("/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/"+sys.argv[1]+"/*/")):
    n=os.path.basename(f[:-1]).split("__")[0]; z=f+"hands.npz"; k=c.setdefault(n,[0,0]); k[0]+=1
    try:
        import numpy as np; k[1]+=len(np.load(z)["cube"])>=700
    except Exception: pass
print({a:"%d of %d"%(b[1],b[0]) for a,b in c.items()})
E2
for v in "$@"; do J=4 EVERY=${EVERY:-2} $P slip.py $G_$v sim:$G/$v > /tmp/sl_$v.txt 2>&1 & done; wait; for v in "$@"; do sed -n "1p;2p" /tmp/sl_$v.txt | sed "s/.*8-10s/8-10s/; s/ | 10-11.4s/\n   10-11.4s/" | grep -v "^ *$" | cut -c1-330; done
