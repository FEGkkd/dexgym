import json
s39=[[0,'s_39000']]; D='/DATA/dexgym/wristobs/tmp/m2/b/'
for i,sd in ((1,11),(2,12)): json.dump(dict(m=3072,seed=sd,until=290,groups=[dict(name='wide',nets=s39,mu=[.28,.52],esd=3.,zsd=2.,armlag=.115,flag=[.005,.05])]),open(D+f'w{i}.json','w'))
