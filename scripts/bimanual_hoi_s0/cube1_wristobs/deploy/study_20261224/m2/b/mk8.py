import json
D='/DATA/dexgym/wristobs/tmp/m2/b/'; h=lambda x,y,z=0: [[x/2,y/2,z/2],[-x/2,-y/2,-z/2]]
C=[('A lab L-R +6 +6',dict(more=h(-6,-6))),('B Rmiddle open 3',dict(zadd={'29':-3,'28':-3})),('C tilt+lab+4+4',dict(more=h(-4,-4),zadd={'17':-4,'13':4})),('E as measured',{})]
S=[('h1 (x41 from 5.8)',[[0,'s_39000'],[290,'x_41000']]),('x41 from 3.3',[[0,'s_39000'],[165,'x_41000']]),('x41 from 3.5',[[0,'s_39000'],[175,'x_41000']]),('x41 from 3.7',[[0,'s_39000'],[185,'x_41000']]),('v41 3.5, x41 5.8',[[0,'s_39000'],[175,'v_41000'],[290,'x_41000']])]
G=[dict(o,name=f'{c} | {n}',nets=s) for c,o in C for n,s in S]
json.dump(dict(m=128,seed=51,mu=[.3,.5],armlag=.115,groups=G),open(D+'n4.json','w'))
