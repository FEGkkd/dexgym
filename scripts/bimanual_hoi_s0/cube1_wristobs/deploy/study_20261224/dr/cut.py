import json
D="/DATA/dexgym/wristobs/tmp/dr/"; f=D+"batch_002.json"; b=json.load(open(f)); r=json.load(open(D+"rest.json"))
if len(b)==48:
    json.dump(b[:24],open(f,"w")); json.dump([["new1_h1","41000",c] for c in b[24:]]+r,open(D+"rest.json","w"))
s=open(D+"take.py").read().replace("<48","<24").replace("[:48]","[:24]"); open(D+"take.py","w").write(s); print(len(b),len(r))
