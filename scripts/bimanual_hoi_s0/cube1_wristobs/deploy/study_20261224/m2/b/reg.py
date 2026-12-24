import sys,numpy as np,json
Jn=[f'{h}{f}{j}' for h in 'LR' for f in 'thumb index middle ring little'.split() for j in range(4)]; Fi=[f'{h}{f}' for h in 'LR' for f in 'thumb index middle ring little'.split()]
def main():
    D='/DATA/dexgym/wristobs/tmp/m2/b/'; z=np.load(D+sys.argv[1]+'.npz'); rec=z['rec']; zz=rec[:,:,2]; al=rec[:,:,-1]>0; n=len(zz); T=min(55,rec.shape[1]-1)
    late=al[:,T]&(zz[:,T]<-35); early=al[:,45]&(zz[:,45]<-20); print('early',early.sum(),'late',late.sum(),'both',(early&late).sum())
    tt=[34,36,38,40,41,42,43,44,45,46,48,50,51,52,53,54,55,57]; tt=[t for t in tt if t<rec.shape[1]]
    print('time      ',' '.join('%4.1f'%(t/10) for t in tt))
    for q in (10,50,90): print('lag   p%d'%q,' '.join('%4.0f'%np.percentile(zz[late,t],q) for t in tt)); 
    for q in (10,50,90): print('good  p%d'%q,' '.join('%4.0f'%np.percentile(zz[~late,t],q) for t in tt))
    Jn=[f'{h}{f}{j}' for h in 'LR' for f in 'thumb index middle ring little'.split() for j in range(4)]; Fi=[f'{h}{f}' for h in 'LR' for f in 'thumb index middle ring little'.split()]
    W=z['WB'].reshape(n,6)*np.tile([-1,-1,1.],2)*-1   # lab axes, where the hand is minus where the arm believes
    X=np.c_[z['FR'],z['ST'],z['Z'],W,W[:,:3]-W[:,3:],z['start']]; K=['mu '+f for f in Fi]+['strength '+f for f in Fi]+['zero '+j for j in Jn]+['hand off '+a+b for a in 'LR' for b in 'xyz']+['hand off L-R '+b for b in 'xyz']+['start '+a for a in ('x','y','z','rx','ry','rz')]
    keep=X.std(0)>1e-6
    for nm,y in (('late lag 5.5 s',late),('behind at 4.5 s',early),('block behind at 3.7 s (deg, corr)',None)):
        yy=y.astype(float) if y is not None else zz[:,37]
        t=np.array([np.corrcoef(X[:,j],yy)[0,1]*np.sqrt(n) if keep[j] else 0 for j in range(X.shape[1])]); o=np.argsort(-np.abs(t))[:14]; print('\n'+nm,'(z-score of the correlation; %d quantities, 5 %% family limit about 3.5)'%keep.sum())
        for j in o:
            lo,hi=X[:,j]<np.percentile(X[:,j],25),X[:,j]>np.percentile(X[:,j],75); print('  %-22s %5.1f   lowest quarter (%.2f) %.1f%s, highest (%.2f) %.1f'%(K[j],t[j],X[lo,j].mean(),yy[lo].mean()*(100 if y is not None else 1),' %' if y is not None else ' deg',X[hi,j].mean(),yy[hi].mean()*(100 if y is not None else 1)))
if __name__=='__main__': main()
