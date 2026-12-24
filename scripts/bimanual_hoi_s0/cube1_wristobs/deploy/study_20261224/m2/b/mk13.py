import json
D='/DATA/dexgym/wristobs/tmp/m2/b/'; ref=lambda x,y,z=0: [[-x/2,-y/2,z/2],[x/2,y/2,-z/2]]; H=[[0,'s_39000'],[290,'x_41000']]; G=[]
x=lambda k: [[0,'s_39000'],[k,'x_41000']]
for c,(a,b,z),o in (('N1 -6 -6 0',(-6,-6,0),{}),('N2 0 -6 +4',(0,-6,4),{}),('N3 wide -4 -6 +2',(-4,-6,2),dict(esd=2.5,zsd=2.5))):
    for n,s,d in (('h1',H,0),('x41 from 3.3',x(165),0),('x41 from 3.5',x(175),0),('x41 from 3.7',x(185),0),('v41 3.5 x41 5.8',[[0,'s_39000'],[175,'v_41000'],[290,'x_41000']],0),('h1, hands +3 +3',H,3)): G.append(dict(o,name=f'{c} | {n}',nets=s,more=ref(a+d,b+d,z),add=0))
json.dump(dict(m=128,seed=95,mu=[.3,.5],armlag=.115,groups=G),open(D+'n8.json','w'))
