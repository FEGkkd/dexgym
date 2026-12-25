# adds the case field "slips" to the exam simulator: [events per s and finger, shortest, longest (s), lowest, highest friction factor]: a finger loses its hold for a moment, on a face as well as on an edge
p="/DATA/dexgym/wristobs/tmp/sink/check_sim_hold.py"; s=open(p).read()
if "j.get('slips')" not in s:
    a="    def tick(X, fc): tick0(X, fc); feedback(); pictures()\n"; assert s.count(a)==1
    s=s.replace(a,'''    if j.get('slips'):
        sr = np.random.default_rng([j['seed'], 99]); rate, d0_, d1_, f0_, f1_ = j['slips']; fing = [[g for g in range(p.m.ngeom) if p.m.geom_priority[g] == 1 and (mujoco.mj_id2name(p.m, mujoco.mjtObj.mjOBJ_GEOM, g) or '').startswith(f'{x}_finger{i}_')] for x in 'lr' for i in range(1, 6)]; assert all(fing)
        hold0 = [p.m.geom_friction[G, 0].copy() for G in fing]; plan = [sorted((t, t+sr.uniform(d0_, d1_), sr.uniform(f0_, f1_)) for t in sr.uniform(0, 20, sr.poisson(20*rate))) for _ in fing]
    def slips():
        if j.get('slips') and run0[0] is not None:
            for G, h, q in zip(fing, hold0, plan): p.m.geom_friction[G, 0] = h*min([f for a, b, f in q if a <= L.t-run0[0] < b], default=1.)
    def tick(X, fc): slips(); tick0(X, fc); feedback(); pictures()
''')
    open(p+".new","w").write(s); compile(s,p,"exec"); import os,shutil; shutil.copy(p,p.replace(".py","_bak_20261225_2005.py")); os.replace(p+".new",p)
import json,copy
O=[]
for P in ("k8_22000","fc_46000"):
    B=[q for q in json.load(open("/DATA/dexgym/wristobs/tmp/why/short7.json")) if q["name"].startswith("f7_"+P+"__")][:16]
    for q in B:
        k=copy.deepcopy(q); k["mu"]=q["mu"]/.7; k["by_name"]={a:[b[0]/.7,b[1]] for a,b in q["by_name"].items()}
        for n,ch in (("s1",dict(slips=[1.,.1,.4,.2,.5])),("s2",dict(slips=[2.,.1,.4,.1,.4])),("i2",dict(impratio=2.))):
            c=copy.deepcopy(k); c.update(ch); c["name"]=n+"_"+q["name"][3:]; O.append(c)
        c=copy.deepcopy(k); c["mu"]*=.5; c["by_name"]={a:[b[0]*.5,b[1]] for a,b in k["by_name"].items()}; c["name"]="f5_"+q["name"][3:]; O.append(c)
json.dump(O,open("/DATA/dexgym/wristobs/tmp/why/slip1.json","w")); print(len(O),O[0]["by_name"]["l_finger1_"])
