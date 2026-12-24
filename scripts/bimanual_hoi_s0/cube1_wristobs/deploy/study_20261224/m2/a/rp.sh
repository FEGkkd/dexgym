# rp.sh TAG T UNTIL NAME...: recorded commands of 4 failed (G H U V) and 4 joined runs (L P X Y), the block led along its real path until control T and then let go; one physics change per NAME; 8 runs each
cd /DATA/dexgym/wristobs/tmp/m2/a; TAG=$1; T=$2; U=$3; shift 3
/DATA/dexgym/venv/bin/python - "$TAG" $T $U "$@" <<'P'
import sys,json,subprocess,shlex
tag,T,U,names=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4:]; D="artifacts/cube_new1/deploy/new1_s_39000_low.npz"; m1=json.loads(subprocess.run([sys.executable,"mjspec.py","g/m1.json","t"],capture_output=True,text=True).stdout.split("\n")[0].split("=",1)[1])
C=dict(base={},fr75=dict(fr=.75),glove1=dict(glove=[1,1]),glove2=dict(glove=[2,2]),tors=dict(tors=[.006,.0006]),tors2=dict(tors=[.002,.0002]),weak=dict(hkp=.5),skin5=dict(skin=[.02,5]),small=dict(size=[48.35,48.35,98.27]),m1={k:m1[k] for k in("arm","add40","hkp")},noadd=dict(arm=[-.6,-4.2,.2,1.6,.3,1.5]),flip=dict(arm=[-1.2,-8.4,.4,3.2,.6,3.]),lag=dict(hlag=.06),imp=dict(impratio=1.),heavy=dict(grams=90),rmid=dict(add40={"28":-3,"30":-3}),lthu=dict(add40={"0":3,"2":3}),stiff=dict(hkp=1.1),kv=dict(hkv=1.))
v=[]
for n in names: x=dict(C[n],rep=["GHUVLPXY",T]); x.update(until=U); v.append(f"{n}="+json.dumps(x))
open(tag+".args","w").write("\n".join(v))
P
mapfile -t V < $TAG.args; sed 's/^\(.*\)$/\1/' cases_a.py > /dev/null; bash sim_a.sh $TAG 1 60 2 /DATA/dexgym/wristobs/tmp/m2/a/cases_a.py "${V[@]}"
