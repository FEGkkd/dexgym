# take-over from the recorded s39000 states at control $1 (8.0 s = 400) under slower or later arms and under the fitted condition; s39000 against x41000 (= the joined policy after 5.8 s)
cd /DATA/dexgym/wristobs/tmp/m2/a; T=$1; mapfile -t V < <(/DATA/dexgym/venv/bin/python - $T <<'P'
import sys,json,subprocess
T=int(sys.argv[1]); D="artifacts/cube_new1/deploy/new1_"; m1=json.loads(subprocess.run([sys.executable,"mjspec.py","g/m1.json","t"],capture_output=True,text=True).stdout.split("\n")[0].split("=",1)[1])
K=dict(zero_deg=[-3.8,1.0,0.3,1.2,0.8,0.2,-1.4,0,-1.5,-0.2,-0.8,-0.2,-0.4,-1.6,0,-0.4,0.8,-2.2,-0.2,0,-0.7,-0.4,-1.4,1.3,-0.1,-1.4,0.4,-0.2,0,0.3,0.7,-0.3,-0.7,-0.4,-0.3,-0.2,-0.1,0.5,0,0],hands_mm=[[.15,1.4,2.15],[-.15,-1.4,-2.15]],finger_band_deg=11.46)
for n,x in dict(vel22=dict(vel=22),late=dict(slow=[.008]*4+[.058]*3+[.008]*4+[.067]*3),both=dict(vel=22,slow=[.008]*4+[.058]*3+[.008]*4+[.067]*3),m1={k:m1[k] for k in ("arm","add40","hkp")}).items():
    for p,b in (("s39","s_39000"),("x41","x_41000")): print(f"{p}_{n}="+json.dumps(dict(x,bundle=f"{D}{b}_low.npz",rep=["GHUV",T],replay_until=T,correct=K)))
P
); bash sim_a.sh mt_${T}_arm 1 70 2 /DATA/dexgym/wristobs/tmp/m2/a/cases_a.py "${V[@]}"
