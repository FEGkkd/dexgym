import numpy as np,json,collections
from math import comb
D="/DATA/dexgym/wristobs/tmp/m2/c/"; G=collections.defaultdict(list); T=collections.defaultdict(list)
for s in (31,32):
    z=np.load(D+f"pair_{s}.npz",allow_pickle=True); m=int(z["m"])
    for i,n in enumerate(z["names"]):
        c,w=str(n).split(" | "); G[c,w].append(z["good"][i*m:i*m+m]); T[c,w].append(z["at"][i*m:i*m+m]/50)
G={k:np.concatenate(v) for k,v in G.items()}; T={k:np.concatenate(v) for k,v in T.items()}
C=list(dict.fromkeys(k[0] for k in G)); W="v42 pa43 pa44 pb43 pb44".split(); H=[c for c in C if "weak" in c]
print("%-16s"%"",*("%6s"%w for w in W)); [print("%-16s"%c,*("%6d"%G[c,w].sum() for w in W),"/",len(G[c,"v42"])) for c in C]
def p(a,b):
    x,y=int((a&~b).sum()),int((b&~a).sum()); n=x+y; k=min(x,y); return x,y,min(1,2*sum(comb(n,i) for i in range(k+1))/2**n)
for lab,cs in (("hard (4)",H),("ordinary",["ordinary"]),("low friction",["low friction"])):
    J={w:np.concatenate([G[c,w] for c in cs]) for w in W}; print(lab,{w:"%d/%d"%(J[w].sum(),len(J[w])) for w in W}); 
    for a,b in (("v42","pa43"),("v42","pa44"),("v42","pb43"),("v42","pb44"),("pa43","pb43"),("pa44","pb44")): print("   %s only %d, %s only %d, p %.4f"%(a,p(J[a],J[b])[0],b,*p(J[a],J[b])[1:]))
