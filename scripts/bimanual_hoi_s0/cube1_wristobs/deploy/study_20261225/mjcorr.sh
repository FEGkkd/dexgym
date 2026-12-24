# mjcorr.sh HANDS N POLICY...: what would correcting the remaining offset of the two hands bring? The correction is the offset found by the OTHER simulation (GPU fit kf2), not by the one that examines.
cd /DATA/dexgym/wristobs/tmp/ruler; echo 1000 > /proc/self/oom_score_adj; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJ=new1; H=$1; N=$2; shift 2; T=mc_${H}_$(echo "$*" | tr " " "_"); C=/DATA/dexgym/wristobs/tmp/why/$T.json; S=scripts/bimanual_hoi_s0/cube1_wristobs
nice -n 5 /DATA/dexgym/venv/bin/python -W ignore - $H $N $C "$@" <<"E2"
import sys, json, copy, numpy as np, eki_mj as M; h = dict(np.load(M.W+sys.argv[1]+"_hands.npz")); J = M.cases(h, sys.argv[4:], range(int(sys.argv[2]))); o = np.median(np.load(M.W+"kf2_hands.npz")["offset"], 0); K = np.array([[.15, 1.4, 2.15], [-.15, -1.4, -2.15]])
for j in J: j["correct"] = dict(j["correct"], hands_mm=(K+o).round(2).tolist())
print("correction mm", (K+o).round(2).tolist(), "residual in the exam", (np.median(h["offset"], 0)-o).round(1).tolist()); json.dump(J, open(sys.argv[3], "w"))
E2
( cd /DATA/dexgym/wristobs/code; exec 9>/DATA/dexgym/wristobs/tmp/sim.lock; flock 9; J=$(awk '/MemAvailable/{j=int(($2/1024-3500)/250); if(j>11)j=11; print (j<2?2:j)}' /proc/meminfo)
  PART=stick CARD=1 nice -n 5 bash $S/sim2sim/run.sh ../../../../../tmp/sink/wrap.py ../tmp/sink/check_sim_hold.py artifacts/cube_new1/runs/new1_s/checkpoint_39000.actor.pt artifacts/cube_new1/deploy/new1_v_42000_low.npz artifacts/cube_new1/sim2sim/$T $J $C > ../logs/$T.log 2>&1 )
python3 - $T <<"E2"
import json, sys, glob, math
def rd(f): return {r["name"]: r["result"] == "end" for r in (json.loads(l) for l in open(f, errors="ignore") if l.startswith("{") and '"result"' in l)}
L = "/DATA/dexgym/wristobs/logs/"; b = {}; [b.update(rd(f)) for f in glob.glob(L+"mx_mjw_*.log")]; d = rd(L+sys.argv[1]+".log")
for p in sorted({k.split("__")[0] for k in d}):
    n = [k for k in d if k.split("__")[0] == p and k in b]; u = sum(d[k] and not b[k] for k in n); w = sum(b[k] and not d[k] for k in n); m = u+w; q = min(1, 2*sum(math.comb(m, k) for k in range(min(u, w)+1))/2**m) if m else 1
    print("corrected %-10s %d / %d, before %d of the same %d | better %d worse %d p %.3f" % (p, sum(v for k, v in d.items() if k.startswith(p+"__")), sum(k.startswith(p+"__") for k in d), sum(b[k] for k in n), len(n), u, w, q))
E2
