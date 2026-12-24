import json
D='/DATA/dexgym/wristobs/tmp/m2/b/'; lab=lambda x,y,z=0: [[-x/2,-y/2,z/2],[x/2,y/2,-z/2]]   # wanted lab L-R shift of the hands, given to croll in reference axes
H=[[0,'s_39000'],[290,'x_41000']]
C=[('B Rmiddle open 3',(0,0),dict(zadd={'29':-3,'28':-3})),('E as measured',(0,0),{}),('A lab L-R +6 +6',(6,6),{})]; G=[]
for c,(x,y),o in C:
    for sx,sy in ((0,0),(-3,-3),(-5,-5),(-4,0),(0,-4)): G.append(dict(o,name=f'{c} | shift {sx:+d} {sy:+d}',nets=H,more=lab(x+sx,y+sy)))
    G.append(dict(o,name=f'{c} | wrists -3 -3, 3.4-4.5 s',nets=H,more=lab(x,y),wcmd=[[165,230,[[-1.5,-1.5,0],[1.5,1.5,0]]]]))
json.dump(dict(m=128,seed=61,mu=[.3,.5],armlag=.115,groups=G),open(D+'n5.json','w'))
