# takesum.py: takeover tests: per start state and network success (held, within 30 deg at the end), kept to the end, error at 1, 2 s after the takeover
from lib import *; from whysum import runs,one; from collections import defaultdict; import os
S=W+'code/artifacts/cube_new1/sim2sim/'; G=defaultdict(list)
for g in sorted(os.listdir(S)):
    if g.startswith('wt_') and os.path.exists(W+f'logs/{g}.done'):
        for v,c,h in runs(g): v=v.replace('t400','GH400').replace('t470','GH470'); G[(v.split('_',1)[0],g.split('_x')[-1].split('_')[0],v.split('_',1)[1])].append((h,c))
print('%-8s %4s %-9s %9s %8s | median error at takeover, +0.5, +1, +2 s | sink>12 | per run letter'%('state','x','network','success','to end'))
for k,V in sorted(G.items()):
    t=int(''.join(x for x in k[0] if x.isdigit())); o=[one(h) for h,_ in V]; e=np.array([[h['err'][min(t+d,len(h['err'])-1),1] for d in (-1,25,50,100)] for h,_ in V]); by=defaultdict(lambda:[0,0])
    for x,(h,c) in zip(o,V): by[c[-1]][0]+=x['ok']; by[c[-1]][1]+=1
    print('%-8s %4s %-9s %4d /%3d %5d |'%(*k,sum(x['ok'] for x in o),len(o),sum(x['n']>=714 for x in o)),' '.join('%4.0f'%x for x in np.median(e,0)),'| %d |'%sum(x['z']<-12 for x in o),' '.join('%s %d/%d'%(a,*b) for a,b in sorted(by.items())))
