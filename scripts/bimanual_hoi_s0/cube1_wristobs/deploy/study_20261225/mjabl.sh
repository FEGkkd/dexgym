# mjabl.sh HANDS N POLICY...: two-arm exam with one gap taken away at a time: which gap makes the clip hard? Same hands, seeds and starts in every variant.
cd /DATA/dexgym/wristobs/tmp/ruler; echo 1000 > /proc/self/oom_score_adj; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJ=new1; H=$1; N=$2; shift 2; T=ma_${H}_${TAGX}$(echo "$*" | tr " " "_"); C=/DATA/dexgym/wristobs/tmp/why/$T.json; S=scripts/bimanual_hoi_s0/cube1_wristobs
nice -n 5 /DATA/dexgym/venv/bin/python -W ignore - $H $N $C "$@" <<"E2"
import sys, json, copy, numpy as np, eki_mj as M; h = dict(np.load(M.W+sys.argv[1]+"_hands.npz")); J = M.cases(h, sys.argv[4:], range(int(sys.argv[2]))); K = json.load(open(M.D+"measured_hand.json"))
def off(j, k):
    j = copy.deepcopy(j)
    if k == "arm_delay": j["slow"] = 0.
    if k == "hard_early": j["skin"], j["glove"] = [.1, 3.], [0., 0.]
    if k == "strength": j["hkp"] = [1.]*len(j["hkp"])
    if k == "friction": j["mu"] = .5; j["by_name"] = {a: [.5, 0] for a in j["by_name"]}
    if k == "joint_fric": j["hfric"] = [.05]*len(j["hfric"])
    if k == "hand_offset": j["arm_mm"] = [[.15, 1.4, 2.15], [-.15, -1.4, -2.15]]
    if k == "zero": j["zero"] = [round(float(z), 2) for z in K["zero_deg"]]
    if k == "vision": j["noise"], j["cal_mm"], j["cal_deg"] = 0, 0, 0
    if k == "vis_noise": j["noise"] = 0
    if k == "vis_const": j["cal_mm"], j["cal_deg"] = 0, 0
    if k == "vis_age": j["age_ms"] = [30, 31]
    if k == "start": j["start"] = [0.]*6
    j["name"] = k+"__"+j["name"]; return j
V = [off(j, k) for k in (__import__("os").environ.get("KEYS") or "arm_delay hard_early strength friction joint_fric hand_offset zero vision start").split() for j in J]; json.dump(V, open(sys.argv[3], "w")); print(len(V), "runs", flush=True)
E2
( cd /DATA/dexgym/wristobs/code; exec 9>/DATA/dexgym/wristobs/tmp/sim.lock; flock 9; J=$(awk '/MemAvailable/{j=int(($2/1024-3500)/250); if(j>11)j=11; print (j<2?2:j)}' /proc/meminfo)
  PART=stick CARD=1 nice -n 5 bash $S/sim2sim/run.sh ../../../../../tmp/sink/wrap.py ../tmp/sink/check_sim_hold.py artifacts/cube_new1/runs/new1_s/checkpoint_39000.actor.pt artifacts/cube_new1/deploy/new1_v_42000_low.npz artifacts/cube_new1/sim2sim/$T $J $C > ../logs/$T.log 2>&1 ); echo ablation done
