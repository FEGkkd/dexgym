import json
D='/DATA/dexgym/wristobs/tmp/m2/b/'; lab=lambda x,y,z=0: [[-x/2,-y/2,z/2],[x/2,y/2,-z/2]]
H=[[0,'s_39000'],[290,'x_41000']]; B=dict(zadd={'29':-3,'28':-3}); G=[]
for c,o in (('E as measured',{}),('F no contact offset',dict(add=0)),('B Rmiddle open 3',B)):
    for s in (0,-3): G.append(dict(o,name=f'{c} | shift {s} {s}',nets=H,more=lab(s,s)))
json.dump(dict(m=256,seed=71,mu=[.3,.5],armlag=.115,groups=G),open(D+'n6.json','w'))
c=json.load(open('/DATA/dexgym/wristobs/tmp/m2/b/m2b_off_x1.json'))[0]['correct']; print(c['hands_mm']); m=c['hands_mm']; c2=dict(c,hands_mm=[[m[0][0]+1.5,m[0][1]+1.5,m[0][2]],[m[1][0]-1.5,m[1][1]-1.5,m[1][2]]]); print(c2['hands_mm'])
B1='artifacts/cube_new1/deploy/new1_h1_41000_low.npz'; off='"arm":[3,3,0,-3,-3,0]'; cj=json.dumps(c2,separators=(',',':'))
s=f"""bash brep.sh m2b_fix_x1 {B1} 300 1 80 8 'corr_off={{{off},"correct":{cj}}}' 'h2_off={{{off},"bundle":"{D}h2_175.npz"}}'; sleep 1
bash brep.sh m2b_full1_x1 {B1} 714 1 90 4 'h1_off={{{off}}}' 'corr_off={{{off},"correct":{cj}}}'; sleep 1
bash brep.sh m2b_full2_x1 {B1} 714 1 90 4 'h1={{}}' 'corr={{"correct":{cj}}}'; sleep 1
bash brep.sh m2b_full3_x1 {B1} 714 1 94 4 'h1_off={{{off}}}' 'corr_off={{{off},"correct":{cj}}}'; sleep 1
bash brep.sh m2b_full4_x1 {B1} 714 1 94 4 'h1={{}}' 'corr={{"correct":{cj}}}'
"""; open(D+'q8.sh','w').write(s)
