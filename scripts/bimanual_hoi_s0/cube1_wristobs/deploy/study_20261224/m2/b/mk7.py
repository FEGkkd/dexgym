import json
D='/DATA/dexgym/wristobs/tmp/m2/b/'; h=lambda x,y,z=0: [[x/2,y/2,z/2],[-x/2,-y/2,-z/2]]
C=[('A hands lab L-R +6 +6',dict(more=h(-6,-6))),('B Rmiddle more open 3',dict(zadd={'29':-3,'28':-3})),('C tilt Llit1/Lring1 + lab+4+4',dict(more=h(-4,-4),zadd={'17':-4,'13':4})),('D friction .2-.3',dict(mu=[.2,.3])),('E as measured',{})]
G=[dict(o,name=f'{c[0]} {n}',nets=[[0,n]]) for c,o in C for n in ('s_39000','v_41000','v_43000','z_40000')]
json.dump(dict(m=128,seed=41,until=300,mu=[.3,.5],armlag=.115,groups=G),open(D+'n3.json','w'))
