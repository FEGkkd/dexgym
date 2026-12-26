import json
D='/DATA/dexgym/wristobs/tmp/m2/b/'; ref=lambda x,y,z=0: [[-x/2,-y/2,z/2],[x/2,y/2,-z/2]]; G=[]
s=[[0,'s_39000']]
for x,y,z in ((0,0,0),(-3,-3,0),(-6,-6,0),(-6,0,0),(0,-6,0),(0,-9,0),(0,0,4),(0,0,-4),(0,-6,4),(0,-6,-4),(-6,-6,4)): G.append(dict(name=f'true L-R {x:+d} {y:+d} {z:+d}',nets=s,more=ref(x,y,z),add=0))
G.append(dict(name='-6 -6 v_41000',nets=[[0,'v_41000']],more=ref(-6,-6),add=0)); G.append(dict(name='-6 -6 x41 from 3.5',nets=[[0,'s_39000'],[175,'x_41000']],more=ref(-6,-6),add=0))
json.dump(dict(m=192,seed=81,until=300,mu=[.3,.5],armlag=.115,groups=G),open(D+'n7.json','w'))
