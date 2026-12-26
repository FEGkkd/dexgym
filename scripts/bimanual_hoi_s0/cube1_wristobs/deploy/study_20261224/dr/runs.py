import json,os
def flat(d,p=""):
    o={}
    for k,v in d.items():
        if isinstance(v,dict): o.update(flat(v,p+k+"."))
        else: o[p+k]=v
    return o
S={}
for r in "abcdefghijklmnpqrstuvwxyz": S["new1_"+r]=None
S["new1_zr"]=None
prev=None
for r in S:
    try: m=json.load(open(r+"/manifest.json"))
    except Exception as e: print(r,"no manifest"); continue
    i=m["identity"]; f=flat({k:i.get(k) for k in i if k not in ("campaign","run_id","task_fingerprint","actor_architecture","execution_backend") and i.get(k) is not None and isinstance(i.get(k),dict)}); f.update({k:v for k,v in i.items() if not isinstance(v,dict) and k not in ("run_id","task_fingerprint")})
    ws=m.get("warm_start"); ws=(ws.get("source") or ws.get("checkpoint") or str(ws)[:160]) if isinstance(ws,dict) else ws
    print("=====",r,"| from",str(ws)[-90:])
    if prev is not None:
        for k in sorted(set(f)|set(prev)):
            a,b=prev.get(k),f.get(k)
            if a!=b: print("   ",k,":",str(a)[:110],"->",str(b)[:110])
    prev=f; 
