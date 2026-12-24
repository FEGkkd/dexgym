import json,sys,collections
for n in sys.argv[1:]:
    tot=collections.defaultdict(lambda:[0,0])
    for g in ("0.7","1"):
        for z in ("32","40"):
            c=collections.defaultdict(list)
            try: d=json.load(open(f"/DATA/dexgym/wristobs/code/artifacts/cube_new1/sim2sim/{n}_x{g}_{z}/stick.json"))
            except Exception: print(n,g,z,"missing"); continue
            for r in d: c[r["name"].split("__")[0]].append(r["result"])
            print(n,"friction x",g,"seed",z,{k:"%d/%d"%(sum(x=="end" for x in v),len(v)) for k,v in c.items()})
            for k,v in c.items(): tot[g,k][0]+=sum(x=="end" for x in v); tot[g,k][1]+=len(v)
    print(n,"sum",{f"x{g} {k}":"%d/%d"%tuple(v) for (g,k),v in tot.items()})
