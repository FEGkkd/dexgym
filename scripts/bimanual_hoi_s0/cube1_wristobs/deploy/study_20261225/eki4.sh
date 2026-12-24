# eki4.sh NAME ITERS [CHUNKS]: like eki3.sh with x41 (whole clip) as fourth policy, in chunks of 64 hands, so that it fits beside a running training (about 4 GB). From NAME0_hands.npz / NAME0_x.npy.
cd /DATA/dexgym/wristobs/tmp/m2/c; export NW=46 X41=1 OPENBLAS_NUM_THREADS=4 PYTHONPATH=/DATA/dexgym/wristobs/tmp/ruler; P="/DATA/dexgym/venv/bin/python -W ignore"; E=../../ruler/eki.py; T=$1; C=${3:-8}
for i in $(seq 0 $2); do n=$T$i
 $P - $n $C $i <<"P"
import sys, json, numpy as np; n, C, i = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); h = dict(np.load(n+"_hands.npz")); m = len(h["hard"])//C
G = [dict(name="v42", nets=[[0, "v_42000"]]), dict(name="s39", nets=[[0, "s_39000"]]), dict(name="h1", nets=[[0, "s_39000"], [290, "x_41000"]]), dict(name="x41", nets=[[0, "x_41000"]])]
for c in range(C): np.savez(f"{n}c{c}_hands.npz", **{k: v[c*m:(c+1)*m] for k, v in h.items()}); json.dump(dict(m=m, seed=300+10*i+c, hands=f"{n}c{c}_hands.npz", start=[0, 6, 0, 8], groups=G), open(f"{n}c{c}.json", "w"))
P
 for c in $(seq 0 $((C-1))); do NEED=6500 XV="DEXGYM_SKIN_RANGE=0.1,3,0.9,1 DEXGYM_GLOVE_MM=0,3.5" ARENA=${ARENA:-2.5} CARD=0 bash croll4.sh ${n}c$c; done
 $P - $n $C <<"P"
import sys, numpy as np; n, C = sys.argv[1], int(sys.argv[2]); Z = [np.load(f"{n}c{c}.npz", allow_pickle=True) for c in range(C)]; m = int(Z[0]["m"]); N = Z[0]["names"]
j = lambda k: np.concatenate([np.concatenate([z[k][g*m:(g+1)*m] for z in Z]) for g in range(len(N))]); o = {k: j(k) for k in ("rec", "good", "at", "kind", "alive")}; np.savez(n+".npz", names=N, m=m*C, **o)
for g, k in enumerate(N): q = o["good"][g*m*C:(g+1)*m*C]; a = o["at"][g*m*C:(g+1)*m*C][~q]/50; print("%-6s %4d / %d %5.1f %% | lost <4.6 %3d 4.6-5.8 %3d 5.8-8.6 %3d 8.6-10.6 %3d later %3d" % (k, q.sum(), len(q), 100*q.mean(), *np.histogram(a, [0, 4.6, 5.8, 8.6, 10.6, 99])[0]))
P
 if [ $i = $2 ]; then $P $E step $n - $2; else $P $E step $n $T$((i+1)) $2; fi; done; echo "fit done"
