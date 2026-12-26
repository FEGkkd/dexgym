# right thumb and ring load (command minus angle) at 7.70-7.80 s and their commands and angles: simulated runs of 39000, h1 and other policies, against the robot
from lib import *; import glob; from whysum import runs
def show(lab,c,q): 
    s=slice(385,391); l=(c-q)[:,s].mean(1); C_=c[:,s].mean(1); Q_=q[:,s].mean(1); print('%-30s n %3d'%(lab,len(c)),' '.join('%s load %5.1f (sd %.1f) angle %4.0f |'%(J[j],np.median(l[:,j]),l[:,j].std(),np.median(Q_[:,j])) for j in (20,21,32,33)))
for lab,rs in (('robot noon 39000',NOON),('robot successes h1',SUC)):
    o=[rec(r) for r in rs]; show(lab,np.degrees([x['cmd'][:450,14:] for x in o]),np.degrees([x['joints'][:450,14:] for x in o]))
for g in sys.argv[1:]:
    h=[np.degrees(x['hands'][:450]) for _,_,x in runs(g) if len(x['hands'])>=450]; h=np.array(h); show(g,h[:,:,:40],h[:,:,40:])
