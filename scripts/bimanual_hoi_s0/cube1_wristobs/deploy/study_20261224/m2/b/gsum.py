# groups of a GPU batch: lag counts with the right alive column; paired comparison with the first group (McNemar, exact)
import sys,numpy as np; from scipy.stats import binomtest
for f in sys.argv[1:]:
    z=np.load(f'/DATA/dexgym/wristobs/tmp/m2/b/{f}.npz'); rec=z['rec']; m=int(z['m']); print(f,'robots per group',m); T=min(55,rec.shape[1]-1); gd=z["good"]; ref=None
    for i,n in enumerate(z['names']):
        r=rec[i*m:i*m+m]; al=r[:,:,-1]>0; q=r[:,:,2]; e=(q[:,45]<-20)&al[:,45]; l=(q[:,T]<-35)&al[:,T]; lost=~al[:,T]; last=min(59,rec.shape[1]-1); g_=int(gd[i*m:i*m+m].sum()); bad=lost|((np.abs(r[:,last,:3]).max(1)>30)); both=e&l
        if ref is None or ('|' in n and n.split('|')[0]!=pre): ref=(both,l|lost,gd[i*m:i*m+m]); p=''; pre=n.split('|')[0] if '|' in n else n; pre=pre if '|' in n else None
        else:
            a,b=((l|lost)&~ref[1]).sum(),(~(l|lost)&ref[1]).sum(); g0,g1=ref[2],gd[i*m:i*m+m]; c,d=(g1&~g0).sum(),(~g1&g0).sum(); p='lag or lost against first: +%d -%d p=%.2g; end ok +%d -%d p=%.2g'%(a,b,binomtest(int(a),int(a+b)).pvalue if a+b else 1,c,d,binomtest(int(c),int(c+d)).pvalue if c+d else 1)
        print('  %-26s behind>20 at 4.5 s %3d (%4.1f %%) | lag>35 at 5.5 s %3d (%4.1f %%) | robot type (both) %3d | lost by 5.5 s %3d | worse than 30 deg at %.1f s or lost %3d | to the end ok %3d | %s'%(n,e.sum(),100*e.mean(),l.sum(),100*l.mean(),both.sum(),lost.sum(),last/10,bad.sum(),g_,p))
