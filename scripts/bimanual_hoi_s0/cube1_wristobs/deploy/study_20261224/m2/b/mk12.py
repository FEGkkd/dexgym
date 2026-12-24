import json
D='/DATA/dexgym/wristobs/tmp/m2/b/'; ref=lambda x,y,z=0: [[-x/2,-y/2,z/2],[x/2,y/2,-z/2]]; s=[[0,'s_39000']]
json.dump(dict(m=3072,seed=91,until=290,mu=[.3,.5],armlag=.115,groups=[dict(name='wide neg',nets=s,more=ref(-4,-6,2),add=0,esd=2.5,zsd=2.5)]),open(D+'w3.json','w'))
B1='artifacts/cube_new1/deploy/new1_h1_41000_low.npz'; off='"arm":[-3.6,-7.2,0.2,4.6,3.3,1.5]'; h2=f'"bundle":"{D}h2_175.npz"'
open(D+'q9.sh','w').write(f"""bash brep.sh m2b_neg_x1 {B1} 300 1 100 8 'h1_neg={{{off}}}' 'h2_neg={{{off},{h2}}}'; sleep 1
bash brep.sh m2b_nfull1_x1 {B1} 714 1 100 4 'h1_neg={{{off}}}' 'h2_neg={{{off},{h2}}}'; sleep 1
bash brep.sh m2b_nfull2_x1 {B1} 714 1 100 4 'h1={{}}' 'h2={{{h2}}}'; sleep 1
bash brep.sh m2b_nfull3_x1 {B1} 714 1 104 4 'h1_neg={{{off}}}' 'h2_neg={{{off},{h2}}}'; sleep 1
bash brep.sh m2b_nfull4_x1 {B1} 714 1 104 4 'h1={{}}' 'h2={{{h2}}}'
""")
