# next round of the search: ranges centred on the estimates of a10.py (json with name -> value), width fixed per kind
import json,sys
est=json.load(open(sys.argv[1])); out=sys.argv[2]; w=json.loads(sys.argv[3]) if len(sys.argv)>3 else {}
H=dict(zero=2.,strength=.25,friction=.1,hand_mm=2.5,hand_deg=1.,pose_mm=1.5,pose_deg=1.5); H.update(w); FN="Lthu Lind Lmid Lrin Llit Rthu Rind Rmid Rrin Rlit".split(); add={}
s=dict(zero_joint=[-.7,.7],jfriction=[.2,1.1],com_mm=[0,0],mass=[.95,1.05],edges=[-1.65,-.05]); s.update({k:[-v,v] for k,v in H.items()})
lim=dict(zero=(-4,4),strength=(.45,1.15),friction=(.32,.48),hand_mm=(-5,5),hand_deg=(-1.5,1.5),pose_mm=(-3,3),pose_deg=(-3.5,3.5))
def put(k,i,v): lo,hi=lim[k]; add[f"{k}:{i}"]=round(min(max(v,lo),hi),3)
for i,f in enumerate(FN): put("zero",i,est[f"zero {f}"]); put("strength",i,est[f"strength {f}"]); put("friction",i,est[f"friction {f}"])
for a,h in enumerate("LR"):
    for b,x in enumerate("xyz"): put("hand_mm",3*a+b,est[f"hand mm {h}{x}"]); put("hand_deg",3*a+b,est[f"hand deg {h}{x}"])
for b,x in enumerate("xyz"): put("pose_mm",b,est["pose mm "+x]); put("pose_deg",b,est["pose deg "+x])
s["add"]=add; json.dump(s,open(out,"w")); print(json.dumps(add))
