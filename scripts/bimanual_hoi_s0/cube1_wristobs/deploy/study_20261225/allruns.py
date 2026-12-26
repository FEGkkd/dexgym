import sys; sys.argv=["x"]; exec(open("track.py").read().split("if __name__")[0]); from pathlib import Path
R=sorted(x.name for x in Path(W+"flip/runs").glob("2026*") if (x/"stamps.npy").exists())
def f(r):
    try:
        n=int((np.load(W+"flip/runs/"+r+"/stamps.npy")[:714,0]>0).sum()); a,m=rb(r); return r,n,a[100:].mean(),m[100:].mean(),a[100:].max(),json.loads(open(W+"flip/runs/"+r+"/meta.json").read())["policy"]
    except Exception as e: return r,0,999,0,0,str(e)[:40]
with Pool(8) as p: X=[x for x in p.map(f,R) if x[1]>700]
for x in sorted(X,key=lambda x:x[2])[:9]: q=x[5]; print(x[0],"mean %.1f deg %.1f mm max %.0f"%x[2:5],(q.get("run"),q.get("iteration")) if isinstance(q,dict) else str(q)[:60])
print(len(X),"full runs of",len(R))
