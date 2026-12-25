# which mixture of the found gaps makes the exam runs look like the robot runs, for four policies at once?  base: exam hands of slip1 without slips
import json,copy,numpy as np,sys
O=[]; B={P:[q for q in json.load(open("/DATA/dexgym/wristobs/tmp/why/slip1.json")) if q["name"].startswith("s2_"+P+"__")] for P in ("k8_22000","fc_46000")}
def short(k,degL,degR,rng,per):   # every bending joint of a finger stands this much more open than its encoder says; per finger +- per
    z=np.array(eval(k["zero"]) if isinstance(k["zero"],str) else k["zero"],float).reshape(10,4)
    for f in range(10): z[f,[0,2,3]]+=((degL if f<5 else degR)+rng.uniform(-per,per))/1.
    k["zero"]=z.ravel().tolist()
V=dict(a=(-3,-3,2,[2.,.1,.4,.1,.4],0),b=(-4,-4,2,[1.,.1,.4,.2,.5],0),c=(-4,-4,2,None,0),d=(-2,-4,2,[2.,.1,.4,.1,.4],1))
for P,L in B.items():
    for q in L:
        for n,(l,r,per,sl,sh) in V.items():
            k=copy.deepcopy(q); k.pop("slips",None); rng=np.random.default_rng([q["seed"],5]); short(k,l,r,rng,per)
            if sl: k["slips"]=sl
            if sh: k["arm_mm"]=[(np.array(k["arm_mm"][0])+[1.1,-2.3,.9]).tolist(),(np.array(k["arm_mm"][1])+[-1.4,0,-.2]).tolist()]
            k["name"]=n+"_"+q["name"][3:]; O.append(k)
json.dump(O,open("/DATA/dexgym/wristobs/tmp/why/gap2.json","w")); print(len(O))
