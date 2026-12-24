import json
s39=[[0,'s_39000']]; D='/DATA/dexgym/wristobs/tmp/m2/b/'; mu=[.3,.5]
json.dump(dict(m=3072,seed=2,until=290,groups=[dict(name='one',nets=s39,mu=mu)]),open(D+'r1.json','w'))
h=lambda x,y,z: [[x/2,y/2,z/2],[-x/2,-y/2,-z/2]]
G=[dict(name='base')]+[dict(name=f'L-R {n}{s:+d}mm',more=h(*[(s if k==i else 0) for k in range(3)])) for i,n in enumerate('xyz') for s in (-4,4)]
G+=[dict(name='arm lag .13',armlag=.13),dict(name='arm lag .07',armlag=.07),dict(name='finger lag .04-.07',flag=[.04,.07]),dict(name='weak fingers .5-.6',stiff=[.5,.6]),dict(name='strong 1-1.1',stiff=[1.,1.1])]
json.dump(dict(m=256,seed=3,until=290,mu=mu,groups=[dict(g,nets=s39) for g in G]),open(D+'g2.json','w'))
