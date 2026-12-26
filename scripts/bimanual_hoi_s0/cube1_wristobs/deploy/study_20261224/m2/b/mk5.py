import json
s39=[[0,'s_39000']]; D='/DATA/dexgym/wristobs/tmp/m2/b/'; C=dict(m=256,seed=31,until=300,mu=[.3,.5],armlag=.115)
h=lambda x,y,z=0: [[x/2,y/2,z/2],[-x/2,-y/2,-z/2]]   # reference axes; lab = -x, -y
G=[dict(name='base'),dict(name='lab L-R +4 +4',more=h(-4,-4)),dict(name='lab L-R +6 +6',more=h(-6,-6)),dict(name='lab +4 +4 mu .3',more=h(-4,-4),mu=[.3,.32]),dict(name='lab +4 +4 z+4',more=h(-4,-4,4)),dict(name='lab +4 +4 z-4',more=h(-4,-4,-4)),
 dict(name='lab +4 +4 Rmid1-2 Rmid0-2',more=h(-4,-4),zadd={'29':-2,'28':-2}),dict(name='Rmid1-3 Rmid0-3',zadd={'29':-3,'28':-3}),dict(name='tilt: Llit1-4 Lring1+4',zadd={'17':-4,'13':4}),dict(name='tilt and lab +4 +4',more=h(-4,-4),zadd={'17':-4,'13':4}),dict(name='picture 12 deg tilt',rotbias=[12,0,0]),dict(name='picture -10 deg long axis',rotbias=[0,0,-10]),dict(name='picture +10 deg long axis',rotbias=[0,0,10])]
json.dump(dict(C,groups=[dict(g,nets=s39) for g in G]),open(D+'g3.json','w'))
