# paired comparison of GPU blocks: late loss (lost after 9.5 s or still off at the end) of s39000 against each part swap, same simulated robots; exact sign test
import sys,numpy as np; from math import comb
labs=sys.argv[2].split(","); z=np.load(sys.argv[1]); G,A=z["good"],z["at"]; bad=(~G)&((A>=9.5)|(A<0)); early=(~G)&(A>=0)&(A<9.5); n=G.shape[1]
for i,l in enumerate(labs):
    ok=~early[0]&~early[i]; b=int((bad[0]&~bad[i]&ok).sum()); c=int((~bad[0]&bad[i]&ok).sum()); m=b+c; p=min(1.,2*sum(comb(m,k) for k in range(min(b,c)+1))/2**m) if m else 1.
    print("%-14s finished %d/%d, lost late %d ; against s39: repaired %d, newly lost %d, p=%.2g"%(l,G[i].sum(),n,bad[i].sum(),b,c,p))
