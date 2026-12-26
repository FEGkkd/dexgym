# lift.sh: the six robot runs of fc46000 put back into the two-arm simulation: recorded commands, block drawn along the robot's path until 7.4 s, then let go. Does the right end lift in runs 5 and 6 only? 6 hands, as fitted / right middle, ring, little finger 4 deg short / friction 0.3 / both
cd /DATA/dexgym/wristobs/tmp; echo 1000 > /proc/self/oom_score_adj; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJ=new1; S=scripts/bimanual_hoi_s0/cube1_wristobs; T=lift46; P="/DATA/dexgym/venv/bin/python -W ignore"; B=/DATA/dexgym/wristobs/code/artifacts/cube_new1/deploy/new1_fc_46000_low.npz; mkdir -p why/rep46; i=0; A=""
for r in $(ls flip/runs | grep 20261225T1); do i=$((i+1)); A="$A f$i=/DATA/dexgym/wristobs/tmp/flip/runs/$r:$B"; done
HOME=/DATA/dexgym/wristobs/tmp/m2/home $P ../code/$S/deploy/replay_inputs.py why/rep46 $A || exit 1
$P - <<'E2'
import json,copy,glob,numpy as np
late=[json.load(open(f)) for f in glob.glob("why/*.json")]; late=[j["pull"][1:] for J in late if isinstance(J,list) for j in J if isinstance(j,dict) and j.get("pull")]; print("pull settings used before",sorted(set(map(str,late)))[:6]); lag=late[0][0] if late else 2
J=[j for j in json.load(open("why/my_mjw_kc_06000_fc_46000_s_39000_x_41000_h1_41000.json")) if j["name"].startswith("fc_46000__")][:6]; S=json.load(open("why/rep46/starts.json")); W="/DATA/dexgym/wristobs/tmp/why/rep46/"; O=[]
for r in ("f1","f2","f3","f4","f5","f6"):
    for j in J:
        for v in ("fit","mid4","mu3","both"):
            k=copy.deepcopy(j); k.update(name=f"{v}{r}__{j['name'].split('__')[1]}",start=S[r],replay=W+r+".npy",pull=[W+r+"_cube.npy",lag,370],until=460)
            if v in ("mid4","both"): q=np.array(k["zero"],float); [q.__setitem__(slice(20+4*i,24+4*i),q[20+4*i:24+4*i]-4*np.array([1,0,1,1])) for i in (2,3,4)]; k["zero"]=q.tolist()
            if v in ("mu3","both"): k["mu"]=.3; k["by_name"]={a:[.3,b[1]] for a,b in k["by_name"].items()}
            O.append(k)
json.dump(O,open("why/lift46.json","w")); print(len(O),"cases",S)
E2
( cd /DATA/dexgym/wristobs/code; exec 9>/DATA/dexgym/wristobs/tmp/sim.lock; flock 9; J=$(awk '/MemAvailable/{j=int(($2/1024-3500)/250); if(j>11)j=11; print (j<2?2:j)}' /proc/meminfo); date +%T
  PART=stick CARD=1 nice -n 5 bash $S/sim2sim/run.sh ../../../../../tmp/sink/wrap.py ../tmp/sink/check_sim_hold.py artifacts/cube_new1/runs/new1_s/checkpoint_39000.actor.pt artifacts/cube_new1/deploy/new1_v_42000_low.npz artifacts/cube_new1/sim2sim/$T $J ../tmp/why/lift46.json > ../logs/$T.log 2>&1 ); date +%T; echo done > ../logs/lift46.done
