# the exams restricted to seeds 32-35, for the comparison with wy_nc and the hold tests
from whysum import *
for g in sys.argv[1:]:
    o=[one(h) for v,c,h in runs(g) if c.split('_')[-1] in ('32','33','34','35')]; print(g,'success %d/%d'%(sum(x['ok'] for x in o),len(o)),'first turn bad',sum(not x['e4']<30 for x in o))
