import json
D='/DATA/dexgym/wristobs/tmp/m2/b/'; C=dict(mu=[.28,.52],esd=3.,zsd=2.,armlag=.115,flag=[.005,.05],until=300)
n=lambda *a: [[0,a[0]]]+[[k,x] for k,x in a[1:]]
G=[dict(name=x,nets=n(x)) for x in ('s_39000','s_37000','s_38000','s_40000','s_41000','u_41000','u_43000','v_41000','v_43000','x_41000','z_40000','r_32000','m_28000','g_21000')]
json.dump(dict(C,m=256,seed=21,groups=G),open(D+'n1.json','w'))
G=[dict(name=f's39->{b} at {k/50:.1f}',nets=n('s_39000',(k,b))) for b in ('x_41000','v_41000') for k in (150,175,190,205,220,235,250)]
json.dump(dict(C,m=256,seed=21,groups=[dict(name='s_39000',nets=n('s_39000'))]+G),open(D+'n2.json','w'))
