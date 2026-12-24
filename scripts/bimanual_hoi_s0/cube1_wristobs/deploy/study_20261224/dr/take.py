# take.py OUT.json: the next up to 48 runs of the pool with the same policy; the rest stays in rest.json
import json,os,subprocess,sys
D="/DATA/dexgym/wristobs/tmp/dr/"; rest=json.load(open(D+"rest.json")) if os.path.exists(D+"rest.json") else []; n=int(open(D+"pool.at").read()) if os.path.exists(D+"pool.at") else 0
L=[x.split() for x in open(D+"pool.txt") if x.strip()]
while len(rest)<24 and n<len(L):
    r,i,g,z,name=L[n]; n+=1; t=D+"cell.json"
    if subprocess.run([sys.executable,D+"cases.py",t,r,i,g,z,name],stdout=subprocess.DEVNULL).returncode: print("bad",L[n-1],file=sys.stderr); continue
    for c in json.load(open(t)): c["name"]=f"{c['name']}__{r}_{i}_x{g}"; rest.append([r,i,c])
if not rest: sys.exit(1)
key=rest[0][:2]; now=[x for x in rest if x[:2]==key][:24]; keep=[x for x in rest if not any(x is y for y in now)]
json.dump([x[2] for x in now],open(sys.argv[1],"w")); json.dump(keep,open(D+"rest.json","w")); open(D+"pool.at","w").write(str(n)); print(*key)
