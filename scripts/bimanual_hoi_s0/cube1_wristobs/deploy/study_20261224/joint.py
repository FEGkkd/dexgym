exec(open('/DATA/dexgym/wristobs/tmp/sysdiff.py').read().split("T=[(350")[0]); F5=('thumb','index','middle','ring','little'); D=[]
for r,run in (('G','20261224T130614'),('H','20261224T130909')):
    ro=np.load(f'/DATA/dexgym/wristobs/tmp/rob/{run}_obs.npy')[:600].astype(f4); S=np.stack([x[:600,:1199] for x in (np.load(f) for f in sorted(glob.glob(f'/tmp/seen_s_*_{r}.npy'))) if len(x)>=625]).astype(f4); a=act(ro); B=np.stack([act(x) for x in S]); x,y=375,395; e=(a-B.mean(0))[x:y,40:].mean(0); mid=S.mean(0)
    v0=585+396+20; q0=585+396+20; q0=595+90+200+90+36; v0=q0+20
    c=[]
    for j in range(20): q=ro[x:y].copy(); q[:,v0+j]=mid[x:y,v0+j]; c.append((a[x:y]-act(q)).mean(0)[40:]@e/(e@e))
    i=np.argsort(-np.abs(c))[:6]; print('==',run,'share of the 7.5-7.9 s wrist difference by right finger speed:',', '.join('%s J%d %.0f %%'%(F5[k//4],k%4,100*c[k]) for k in i)); D.append((ro,mid,S))
cmd={r:np.load(f'tmp/rep2/{r}.npy') for r in 'GH'}
for k in i[:3]:
    print(f'\nright {F5[k//4]} J{k%4}: time | speed deg/s robot G H, sim | angle deg robot G H, sim | command deg G H')
    for t in range(366,424,2): print('%.2f'%(t/50),'|',' '.join('%5.0f'%np.degrees(D[n][0][t,v0+k]) for n in (0,1)),'%5.0f'%np.degrees(D[0][1][t,v0+k]),'|',' '.join('%5.1f'%np.degrees(D[n][0][t,q0+k]) for n in (0,1)),'%5.1f'%np.degrees(D[0][1][t,q0+k]),'|',' '.join('%5.1f'%np.degrees(cmd[r][t,34+k]) for r in 'GH'))
