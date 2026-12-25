import numpy as np,sys
N="Lth Lin Lmi Lri Lli Rth Rin Rmi Rri Rli".split(); z={}
for f in sys.argv[1:]: z.update(np.load(f))
T=z.pop("T"); t=T*.02; W=[(2,4.8),(4.8,8),(8,10),(10,11.4),(11.4,13.9),(2,13.9)]
K=[k[:-2] for k in z if k.endswith("|G")]
print("touch = gap < 3 mm; edge = touching within 4 mm of an edge of the block.  per window: fingers touching at once | of the touches at an edge % | median way to the edge mm")
for k in K:
    G,E=z[k+"|G"],z[k+"|E"]; row=[]
    for a,b in W:
        s=(t>=a)&(t<b); g=G[:,s]; e=E[:,s]; c=(g<3)&np.isfinite(g); v=np.isfinite(g).all(2); row.append("%.1f %3.0f%% %4.1f"%(c.sum()/v.sum(),100*(e[c]<4).mean(),np.median(e[c])))
    print("%-34s n %2d | "%(k,len(G))," | ".join("%g-%g s: %s"%(a,b,r) for (a,b),r in zip(W,row)))
print("per run, whole motion: touching, edge %, median way")
for k in K:
    G,E=z[k+"|G"],z[k+"|E"]; 
    if k.startswith("rob"): print(k," ; ".join("%.1f %2.0f%% %.1f"%(((g<3)).sum()/np.isfinite(g).all(1).sum(),100*(e[g<3]<4).mean(),np.median(e[g<3])) for g,e in zip(G,E)))
print("per finger, whole motion: touching % of the time / edge % of touches / median way mm")
print("%-34s"%"","  ".join("%9s"%n for n in N))
for k in K:
    G,E=z[k+"|G"],z[k+"|E"]; print("%-34s"%k,"  ".join("%3.0f/%2.0f/%2.0f"%(100*(G[...,i]<3).sum()/np.isfinite(G[...,i]).sum(),100*(E[...,i][G[...,i]<3]<4).mean(),np.median(E[...,i][G[...,i]<3])) for i in range(10)))
