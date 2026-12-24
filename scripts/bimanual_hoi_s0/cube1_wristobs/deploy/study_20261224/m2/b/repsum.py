# replay / take-over from robot states: long-axis error at some times, grouped by the robot run
from simturn import *; from collections import defaultdict
LAG='abcdefg'
for a in sys.argv[1:]:
    G=defaultdict(list)
    for _,n,h in loadg([a]):
        z=zerr(h['cube']); v=n.split('__')[0]; G[v,n[-1]].append([z[t] if len(z)>t else np.nan for t in (185,205,225,245,265,275,290)])
    for v in sorted({k[0] for k in G}):
        print(a,v,'long-axis error at 3.7 4.1 4.5 4.9 5.3 5.5 5.8 s; per robot run (a-g lag, h-l no lag): lag >30 at 5.5')
        tot={}
        for L in 'abcdefghijkl':
            x=np.array(G.get((v,L),[[np.nan]*7])); k=(x[:,5]<-30).sum(); tot.setdefault(L in LAG,[]).append((k,len(x))); print('  ',L,'L' if L in LAG else 'N',' '.join('%5.0f'%q for q in np.nanmedian(x,0)),'| %d of %d'%(k,len(x)),'| at 4.5:',' '.join('%.0f'%q for q in x[:,2]))
        for g in (True,False): print('   ','lag runs' if g else 'no-lag runs','%d of %d'%tuple(np.sum(tot[g],0)))
