from q1b import D as D1; from lib import *
def cross(y,s,v): 
    for k in range(125,175):
        if (y[k]-v)*s>0>=(y[k-1]-v)*s: return round((k-1+(v-y[k-1])/(y[k]-y[k-1]))/50,3)
    return np.nan
for lab,rs in (('39000',NOON+SUC),('x41000',X41)): print('\nZZ',lab,'right wrist passes -5 mm sideways at',[cross(D1[r]['R wrist y'],-1,-5) for r in rs],'command',[cross(D1[r]['R wrist cmd y'],-1,-5) for r in rs],'height 1.8-2.4 s',[round(float(D1[r]['R wrist z'][90:120].mean()),1) for r in rs])
p=lambda k: [round(float(D1[r][k][385:391].mean()),1) for r in NOON+SUC]; 
