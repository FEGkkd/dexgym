# as armrep.sh, whole runs: all of 12-25 and the full runs of 39000 and 42000 of 12-24; for the fit of the real arm's response
echo 1000 > /proc/self/oom_score_adj; cd /DATA/dexgym/wristobs/tmp/ruler; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJ=new1; T=armrep3; export RUNS="$*"; C=/DATA/dexgym/wristobs/tmp/why/$T.json; S=scripts/bimanual_hoi_s0/cube1_wristobs; rm -f ../../logs/$T.done
/DATA/dexgym/venv/bin/python -W ignore - $C <<"E2"
import sys, json, os, numpy as np, eki_mjn as M; W="/DATA/dexgym/wristobs/tmp/"; h=dict(np.load(M.W+"mjs_hands.npz")); os.makedirs(W+"armrep",exist_ok=True); J=[]; R={}
for b in ("flip/runs","m2/runs"):
    for r in sorted(os.listdir(W+b)):
        if r in os.environ["RUNS"].split(): R.setdefault(r,W+b+"/"+r+"/")
    
for r,d in sorted(R.items()):
    if not os.path.exists(d+"cmd.npy"): continue
    n=int((np.load(d+"info.npy")[:,0]>0).sum())
    if n<150: continue
    np.save(W+f"armrep/{r}.npy",np.load(d+"cmd.npy")[:n]); j=M.cases(h,["fc_46000"],[0])[0]; j.update(noise=0,cal_mm=0,cal_deg=0,replay=W+f"armrep/{r}.npy",until=min(n,714),name=r); J.append(j)
json.dump({r:d for r,d in R.items()},open(W+"armrep/dirs3.json","w")); print(len(J),[j["name"][-6:]+":%d"%j["until"] for j in J]); json.dump(J,open(sys.argv[1],"w"))
E2
rm -rf /DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/armrep3; cd /DATA/dexgym/wristobs/code; PART=stick CARD=1 nice -n 3 bash $S/sim2sim/run.sh ../../../../../tmp/sink/wrap.py ../tmp/sink/check_sim_hold.py artifacts/cube_new1/runs/new1_s/checkpoint_39000.actor.pt artifacts/cube_new1/deploy/new1_v_42000_low.npz artifacts/cube_new1/sim2sim/$T 3 $C > ../logs/$T.log 2>&1; touch ../logs/$T.done
