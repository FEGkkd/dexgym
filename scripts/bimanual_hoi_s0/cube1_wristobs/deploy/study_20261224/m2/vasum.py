import numpy as np,sys,collections; from math import comb
k=sys.argv[1]; D="/DATA/dexgym/wristobs/tmp/m2/c/"; G=collections.defaultdict(list)
for s in (51,52):
    try: z=np.load(D+f"va_{k}_{s}.npz",allow_pickle=True)
    except FileNotFoundError: continue
    m=int(z["m"])
    for i,n in enumerate(z["names"]): c,w=str(n).split(" | "); G[c,w].append(z["good"][i*m:i*m+m])
G={a:np.concatenate(v) for a,v in G.items()}; C=list(dict.fromkeys(a[0] for a in G))
def p(a,b): x,y=int((a&~b).sum()),int((b&~a).sum()); n=x+y; q=min(x,y); return x,y,min(1,2*sum(comb(n,i) for i in range(q+1))/2**n)
for c in C: print("%-16s v42 %3d va %3d / %d | v42 only %d, va only %d, p %.4f"%(c,G[c,"v42"].sum(),G[c,"va"].sum(),len(G[c,"v42"]),*p(G[c,"v42"],G[c,"va"])))
H=[c for c in C if "weak" in c]; a,b=(np.concatenate([G[c,w] for c in H]) for w in ("v42","va")); print("hard together v42 %d va %d / %d | %d / %d, p %.4f"%(a.sum(),b.sum(),len(a),*p(a,b)))
