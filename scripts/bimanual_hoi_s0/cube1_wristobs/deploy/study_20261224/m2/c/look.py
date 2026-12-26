import torch,sys
z=torch.load('/DATA/dexgym/wristobs/code/artifacts/cube_new1/runs/new1_u/checkpoint_42000.actor.pt',map_location='cpu',weights_only=False)
def show(x,p='',d=0):
    if isinstance(x,dict):
        for k,v in x.items(): 
            if d<3: show(v,p+'/'+str(k),d+1)
    elif hasattr(x,'shape'): print(p,tuple(x.shape))
    else: print(p,str(x)[:80])
show(z)
