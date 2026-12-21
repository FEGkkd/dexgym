"""Sim-to-sim color diagnostic. Does not tune a model or read real cameras."""
from check_pipeline import *
from projector import D435
base=ROOT/'checks'
data=np.load(base/'nominal.npz')
g,o=[torch.from_numpy(data[k]) for k in ('geo','obj')]
out={}
for cfg in [('priority','surfaces',4,4.6),('dense20','surfaces20k',2,3.4),('dense40','surfaces40k',2,2.6)]:
    name,tmp,s,r=cfg
    cam=D435(base/(tmp+'.npz'),s,radius_mm=r)
    out[name]=color_test(cam,g,o,base)
    print(name,out[name]['metrics'])
(base/'colors.json').write_text(json.dumps(out,indent=2)+'\n')
