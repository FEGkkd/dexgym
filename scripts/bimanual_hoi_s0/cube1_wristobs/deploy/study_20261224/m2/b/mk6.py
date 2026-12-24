import json
D='/DATA/dexgym/wristobs/tmp/m2/b/'; C=dict(mu=[.28,.52],esd=3.,zsd=2.,armlag=.115,flag=[.005,.05],until=300)
n=lambda *a: [[0,a[0]]]+[[k,x] for k,x in a[1:]]
G=[dict(name=f's39->{b} at {k/50:.1f}',nets=n('s_39000',(k,b))) for b in ('x_41000','v_41000') for k in (150,175,200,220,240)]
json.dump(dict(C,m=256,seed=21,groups=[dict(name='s_39000',nets=n('s_39000'))]+G),open(D+'n2.json','w'))
