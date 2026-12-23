# avg.py OUT_RUN ITER run@iter ...: the mean of the weights of several policies of one training lineage, as a new run folder
import sys,torch,os
R='code/artifacts/cube_new1/runs/'; out,it,src=sys.argv[1],sys.argv[2],[x.split('@') for x in sys.argv[3:]]
D=[torch.load(f'{R}{r}/checkpoint_{i}.actor.pt',map_location='cpu',weights_only=False) for r,i in src]
def mean(*x):
    if isinstance(x[0],dict): return type(x[0])((k,mean(*[y[k] for y in x])) for k in x[0])
    if torch.is_tensor(x[0]) and x[0].is_floating_point(): return torch.stack([y.double() for y in x]).mean(0).to(x[0].dtype)
    return x[0]
print({k:type(v).__name__ for k,v in D[0].items()})
def flat(d,p=''):
    for k,v in d.items():
        if isinstance(v,dict): yield from flat(v,p+k+'/')
        elif torch.is_tensor(v) and v.is_floating_point(): yield p+k,v
A=[dict(flat(d)) for d in D]; print('relative distance to the first:',[round(float(sum((a[k]-A[0][k]).double().pow(2).sum() for k in a)**.5/sum(v.double().pow(2).sum() for v in A[0].values())**.5),4) for a in A])
print('normaliser equal:',{k:all(torch.equal(a[k],A[0][k]) for a in A) for k in A[0] if 'norm' in k or 'mean' in k or 'std' in k or 'var' in k})
os.makedirs(R+out,exist_ok=True); torch.save(mean(*D),f'{R}{out}/checkpoint_{it}.actor.pt'); print('saved',out,it)
