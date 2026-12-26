from b1 import *
# block turn about its long axis in fine steps; reference turn of the block about its own long axis; localizer age and held
T=np.arange(186,300,3)
print(' '*10,' '.join('%4.2f'%(t/50) for t in T))
g=np.maximum(np.arange(720)-9,0); g=np.minimum(g,704)
def tw(q): # cumulative turn about own axes
    d=(R.from_quat(q[:-1]).inv()*R.from_quat(q[1:])).as_rotvec(degrees=True); return np.r_[np.zeros((1,3)),np.cumsum(d,0)]
rt=tw(oref[g,3:7]); print('ref z     ',' '.join('%4.0f'%(rt[t,2]-rt[186,2]) for t in T)); print('ref x     ',' '.join('%4.0f'%(rt[t,0]-rt[186,0]) for t in T))
for r in LAG+NO:
    e,p,ok=rot(O[r]); print(r,'L ' if r in LAG else 'N ',' '.join('%4.0f'%e[t,2] for t in T))
print('block turn itself about its long axis, from 3.72 s (ref turn + error)')
for r in LAG+NO:
    e,p,ok=rot(O[r]); print(r,'L ' if r in LAG else 'N ',' '.join('%4.0f'%(rt[t,2]-rt[186,2]+e[t,2]) for t in T))
print('pose age ms / held')
for r in LAG+NO:
    o=O[r]; print(r,'L ' if r in LAG else 'N ',' '.join('%4.0f'%o['info'][t-1:t+2,2].max() for t in T))
