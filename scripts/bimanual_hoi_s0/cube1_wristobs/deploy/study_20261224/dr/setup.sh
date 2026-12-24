cd /DATA/dexgym/wristobs/tmp/dr
python3 - <<'E'
D="/DATA/dexgym/wristobs/code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy_fn"
s=open(D+"/check_sim.py").read()
def r(a,b,n=1):
    global s; assert s.count(a)==n,(s.count(a),a[:80]); s=s.replace(a,b)
r("str(Path(__file__).resolve().parent)",'"%s"'%D)
r("(Path(__file__).parent/'hfric.json')","(Path('%s')/'hfric.json')"%D)
r("Path(__file__).with_name('hbias.json')","Path('%s/hbias.json')"%D); r("Path(__file__).with_name('camera_example.json')","Path('%s/camera_example.json')"%D)
# hold: list of [from control, to control, {joint: deg}]: these joints are held off their command; ramp of 5 controls
r("    if j.get('hbias'):                       # the hand","""    if j.get('hold'):
        push3 = p.push; HZ = []
        for h0, h1, hd in j['hold']: hz = np.zeros(40); [hz.__setitem__(int(k), np.radians(v)) for k, v in hd.items()]; HZ.append((h0, h1, hz))
        p.push = lambda t, arm, hand: push3(t, arm, np.array(hand)+sum(hz*(h0 <= len(hands) < h1)*min(1, (len(hands)-h0+1)/5) for h0, h1, hz in HZ))
    if j.get('hbias'):                       # the hand""")
# stall: [controls, ms]: before these controls the last command stays for ms longer
r("            for _ in range(5): tick(X, fingers); stop = max(","""            if j.get('stall'):
                if k in j['stall'][0] and k: [tick(*sent_last) for _ in range(int(round(j['stall'][1]/1000/TICK)))]
                sent_last = (X, fingers)
            for _ in range(5): tick(X, fingers); stop = max(""")
open("check_sim_dr.py","w").write(s)
E
cat > cases.py <<'E'
# cases.py OUT.json RUN ITER GRIP SEEDS NAME...: the robot exam (exam_robot.sh) with one factor changed per NAME
import json,os,sys,subprocess,numpy as np
D="/DATA/dexgym/wristobs/code/scripts/bimanual_hoi_s0/cube1_wristobs/deploy"; A="/DATA/dexgym/wristobs/code/artifacts/cube_new1"
out,run,it,grip,seeds,names=sys.argv[1],sys.argv[2],sys.argv[3],sys.argv[4],sys.argv[5],sys.argv[6:]
M=json.load(open(D+"/measured_hand.json")); fr=[round(max(x,.6)*1.35,2) for x in M["friction_deg"]]; kv=json.loads("["+open(D+"/finger_kv.txt").read()+"]")
env=dict(os.environ,ARM_ADD="0.6,4.2,-0.2,-1.6,-0.3,-1.5",GRIP=grip,LITTLE="0.06,15",EXTRA=json.dumps(dict(skin=[.1,3],truth=1,hkv=[kv],hfric=fr)),BAND_DEG="11.46",GROUPS="corr")
env["EXTRA"]=json.dumps(dict(skin=[.1,3],truth=1,hkv=kv,hfric=fr))
base=[]
for s in seeds.split(","): base+=json.loads(subprocess.check_output([sys.executable,D+"/gap_draw.py","closed",f"{A}/deploy/{run}_{it}_low.npz","8"],env=dict(env,SEED0=s)))
fric=lambda c,f: dict(c,mu=f,by_name={k:[f,0] for k in c["by_name"]})
K=np.array(base[0]["correct"]["hands_mm"]); zm=np.array(M["zero_deg"]); fit=np.array([.008]*4+[.018]*3+[.008]*4+[.027]*3)
def R(c,n): return np.random.default_rng([c["seed"],n])
def hold(c):   # one or two whole fingers (3 bending joints) 3-7 deg off their command for 0.1-0.4 s, three times in the run
    r=R(c,5); H=[]
    for a in sorted(r.integers(40,650,3)):
        h={}
        for f in r.permutation(10)[:r.integers(1,3)]:
            x=float(r.uniform(3,7)*r.choice([-1,1])); h.update({str(4*f+q):round(x,1) for q in (0,2,3)})
        H.append([int(a),int(a+r.integers(5,21)),h])
    return dict(c,hold=H)
def wrong(c): return dict(c,wrong=[round(float(R(c,6).uniform(1,12)),2),round(float(R(c,7).uniform(.13,.4)),2),-1])
def gap1(c): return dict(c,wrong=[round(float(R(c,6).uniform(1,12)),2),round(float(R(c,7).uniform(.13,.4)),2),0])
off=lambda c: np.array(c["arm_mm"])
F=dict(
 base=lambda c:c,
 # switched off alone
 zero_off=lambda c:dict(c,zero=zm.tolist()), strength_off=lambda c:dict(c,hkp=1.), hfric_off=lambda c:dict(c,hfric=None), hlag_off=lambda c:dict(c,hlag=0),
 arm_off=lambda c:dict(c,arm_mm=(-K).tolist()), skin_off=lambda c:dict(c,skin=None), spring_off=lambda c:dict(c,spring=None), kv_off=lambda c:dict(c,hkv=None), amps_off=lambda c:dict(c,amps=None),
 pose_off=lambda c:dict(c,noise=0,cal_mm=0,cal_deg=0), delay_off=lambda c:dict(c,age_ms=[1,2]), slow_off=lambda c:dict(c,slow=0.), start_off=lambda c:dict(c,start=None,mm=0,deg=0), fric_same=lambda c:fric(c,.4),
 all_off=lambda c:dict(c,zero=zm.tolist(),hkp=1.,hfric=None,hlag=0,arm_mm=(-K).tolist(),skin=None,spring=None,noise=0,cal_mm=0,cal_deg=0,start=None,mm=0,deg=0),
 # at the edge of the training range alone
 fric_20=lambda c:fric(c,.20), fric_25=lambda c:fric(c,.25), fric_66=lambda c:fric(c,.66), fric_30=lambda c:fric(c,.30), fric_50=lambda c:fric(c,.50),
 zero_p3=lambda c:dict(c,zero=(zm+3*np.tile([1,0,1,1],10)).tolist()), zero_m3=lambda c:dict(c,zero=(zm-3*np.tile([1,0,1,1],10)).tolist()),
 zero_rand3=lambda c:dict(c,zero=(zm+np.outer(R(c,1).choice([-3,3],10),[1,0,1,1]).ravel()).tolist()),
 strength_03=lambda c:dict(c,hkp=.3), strength_05=lambda c:dict(c,hkp=.5), strength_11=lambda c:dict(c,hkp=1.1),
 hfric_18=lambda c:dict(c,hfric=[1.8]*40), hlag_60=lambda c:dict(c,hlag=.05), hlag_110=lambda c:dict(c,hlag=.10),
 arm_4=lambda c:dict(c,arm_mm=(-K+R(c,2).choice([-4,4],(2,3))).tolist()), skin_5=lambda c:dict(c,skin=[.1,5]),
 pose_big=lambda c:dict(c,even=None,spin=1,cal_mm=5,cal_deg=4), delay_60=lambda c:dict(c,age_ms=[58,62]), delay_160=lambda c:dict(c,age_ms=[150,160]), hz_20=lambda c:dict(c,hz=20),
 slow_p40=lambda c:dict(c,slow=(fit+.045).tolist()), start_15=lambda c:dict(c,start=None,mm=15,deg=15), grams_84=lambda c:dict(c,grams=84), grams_56=lambda c:dict(c,grams=56),
 size_small=lambda c:dict(c,size=[47.85,47.85,97.77]), size_nom=lambda c:dict(c,size=[50,50,100]), mask=lambda c:dict(c,mask=[.15,5,5]), late_3=lambda c:dict(c,late=[3,3]), late_1=lambda c:dict(c,late=[1,1]),
 push=lambda c:dict(c,force=.8,torque=.025), kick=lambda c:dict(c,hit=.1), bias_f=lambda c:dict(c,hbias=2.),
 # not in the training or the exams
 hold=hold, swap=wrong, gap=gap1, gaps=lambda c:dict(c,loss=.12,gap_s=[.1,.4]), stall40=lambda c:dict(c,stall=[sorted(int(x) for x in R(c,8).integers(30,690,3)),40]), stall200=lambda c:dict(c,stall=[sorted(int(x) for x in R(c,8).integers(30,690,1)),200]),
)
J=[dict(F[n](c),name=c["name"]+"__"+n) for n in names for c in base]
for c in J: c["truth"]=0
json.dump(J,open(out,"w")); print(len(J))
E
cat > run.sh <<'E'
# run.sh RUN ITER GRIP SEEDS NAME...: one batch per NAME through the lock
echo 1000 > /proc/self/oom_score_adj; cd /DATA/dexgym/wristobs/code; export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 TRAJ=new1; S=scripts/bimanual_hoi_s0/cube1_wristobs; P=/DATA/dexgym/venv/bin/python
R=$1 I=$2 G=$3 Z=$4; shift 4
for n in "$@"; do T=dr_${R}_${I}_x${G}_${Z//,/-}_$n; [ -e ../logs/$T.done ] && continue
 $P ../tmp/dr/cases.py ../tmp/dr/$T.json $R $I $G $Z $n > /dev/null || { echo "bad $n"; continue; }
 ( exec 9>/DATA/dexgym/wristobs/tmp/sim.lock; flock 9; while pgrep -f "check_si[m]" >/dev/null; do sleep 1; done
 J=$(awk '/MemAvailable/{j=int(($2/1024-2900)/250); if(j>16)j=16; print (j<2?2:j)}' /proc/meminfo); t=$(date +%s)
 PART=stick CARD=1 bash $S/sim2sim/run.sh ../../../../../tmp/sink/wrap.py ../tmp/dr/check_sim_dr.py artifacts/cube_new1/runs/$R/checkpoint_$I.actor.pt artifacts/cube_new1/deploy/${R}_${I}_low.npz artifacts/cube_new1/sim2sim/$T $J ../tmp/dr/$T.json > ../logs/$T.log 2>&1
 echo done > ../logs/$T.done; echo "$(date +%T) $T $(( $(date +%s)-t )) s $J workers $(tail -1 ../logs/$T.log | cut -c1-80)" >> ../tmp/dr/progress.txt )
done
E
ls -la; ls ../../code/scripts/bimanual_hoi_s0/cube1_wristobs/sim2sim
