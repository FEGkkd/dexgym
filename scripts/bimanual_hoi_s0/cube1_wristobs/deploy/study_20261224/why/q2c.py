# seconds 8 to 12: error of the block (long axis / other), height of the left end, wrists and loads; noon against successes; and pressing of thumb1/ring0 of each network on the same observations at 7.6-7.8 s
from lib import *; from q4 import blk,err; from q1 import own_filtered,SC; from whysum import left_z
Wm=WR[:3,:3]
print('block about its long axis | about the other axes | left end height mm | position error mm'); T=[7.5,8,8.2,8.4,8.6,9,9.5,10,10.5,11,11.5,12,12.5,13]
print('%-7s'%'run',' '.join('%15.1f'%t for t in T))
for r in NOON+SUC:
    o=rec(r); c,ok=blk(o); mm,rv=err(c); s=[]
    for t in T:
        i=int(t*50); s.append('%4.0f|%3.0f|%4.0f|%2.0f'%(rv[i,2],np.linalg.norm(rv[i,:2]),left_z(c[min(i+2,len(c)-1)],i),mm[i]) if i<len(c) else '-')
    print(r,' '.join('%15s'%x for x in s))
f={n:net(n) for n in ['s_39000','s_41000','x_41000','v_41000','u_43000','z_40000']}
print('\nfiltered command of R thumb0 thumb1 ring0 ring1 at 7.6-7.8 s on the same observations, minus 39000 (own history from 6.4 s); and from 7.0 s')
for lab,rs in (('noon',NOON),('successes',SUC)):
    for st in (320,350):
        V={}
        for r in rs:
            X=rec(r)['obs'][st:392]
            for n in f: V.setdefault(n,[]).append((own_filtered(f[n],X,0)*SC)[380-st:391-st].mean(0))
        b=np.mean(V['s_39000'],0); print(lab,st/50,' | '.join('%s '%n+' '.join('%+.1f'%(np.mean(V[n],0)-b)[j] for j in (20,21,32,33)) for n in f if n!='s_39000'))
