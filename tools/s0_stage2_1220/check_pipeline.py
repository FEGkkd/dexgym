"""Full recorded-geometry regression. No gradient, optimization or hardware I/O."""
import torch, numpy as np, json, time
from pathlib import Path
from projector import D435, ROOT, LEVELS
from timing import make_clock,sample_window,OnlineHistory,sample_batch,OnlineBatch
from offline import weight,load_student

def stats(x):
    a=np.array(x)
    return np.round(np.percentile(a,[0,50,90,100]),6).tolist()

def color_test(cam,g,o,base):
    frames=json.loads((base/'ref/frames.json').read_text())['k']
    rows=[]
    for k in frames:
        with np.load(base/'ref'/f'{k:03d}.npz') as ref:
            if 'rgb' not in ref.files:continue
            r=cam(g[k:k+1],o[k:k+1],'L2',key=torch.tensor([k]),diag=True)
            p=r['cloud'][0]
            co=((p[:,:3]-cam.o)@cam.r)@cam.dc+cam.dc_t
            uv=cam._project(co,cam.color).long()
            take=r['keep'][0]
            pred=p[take,3:]*255
            u,v=uv[take].T
            truth=torch.as_tensor(ref['rgb'])[v,u].float()
            err=(pred-truth).abs().mean(-1)
            box=r['box'][0,take]
            rows.append(dict(k=k,mae=err.mean().item(),box_mae=err[box].mean().item(),hand_mae=err[~box].mean().item(),
                             high_err_fraction=(err>35).float().mean().item(),missing=r['color_missing'].float().mean().item()))
    return dict(n=len(rows),metrics={key:stats([r[key] for r in rows]) for key in rows[0] if key!='k'},rows=rows)

@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    base=ROOT/'checks'
    data=np.load(base/'nominal.npz')
    g,o,t,x=[torch.from_numpy(data[k]).float() for k in ('geo','obj','goal','x')]
    st,_=load_student(weight,device='cpu')
    cam=D435()
    report={'frames':len(g),'quantiles':['min','p50','p90','max'],'levels':{}}
    idx=torch.tensor([0,101,248,478,705,943])
    ref0=st.template.current(g,o)
    orig,h=st(x[idx][None],g[idx][None],o[idx][None],t[idx][None])
    assert st.template.target(t[idx]).shape==(6,256,6)
    back=((ref0[...,:3]-cam.o)@cam.r)@cam.r.T+cam.o
    report['roundtrip_mm']=float((back-ref0[...,:3]).norm(dim=-1).max()*1000)
    assert report['roundtrip_mm']<.01
    report['color']=color_test(cam,g,o,base)
    print('native RGB',report['color']['metrics'])
    for le in [*LEVELS[:-1],'L4_normal','L4_busy','L4_load']:
        level=le[:2] if le.startswith('L4') else le
        clk=make_clock(len(g),1000,le[3:]) if level=='L4' else None
        start=time.monotonic()
        nvalid=[];nbox=[];out=[];missing=[];pieces=[];holes=[0,0];eligible=[0,0]
        for i in range(0,len(g),16):
            sl=slice(i,min(i+16,len(g)))
            if clk:
                e=sample_window(g,o,clk,i,sl.stop-i)
                r=cam.timed(e,1000,diag=True)
            else:
                r=cam(g[sl],o[sl],level,key=torch.arange(i,sl.stop),template=st.template,diag=True)
            pc=r['cloud'];pieces.append(pc)
            assert pc.shape==(sl.stop-i,1024,6) and torch.isfinite(pc).all() and r['keep'].all()
            assert (pc[...,3:]>=0).all() and (pc[...,3:]<=1).all()
            nvalid+=r['available'].tolist()
            main=r['keep']&~r.get('extra',torch.zeros_like(r['keep']))
            outside=(((pc[...,:3]<torch.tensor([-.250,-.164,-.220]))|
                       (pc[...,:3]>=torch.tensor([.250,.136,.180]))).any(-1))
            out+=((outside&main).sum(1)/main.sum(1)).tolist()
            if 'box' in r:nbox+=r['box'].sum(1).tolist()
            if 'color_missing' in r:missing+=r['color_missing'].float().mean(1).tolist()
            if 'holes' in r:
                for j in [0,1]:
                    area=r['roi']&r['mask']&(r['edge']==j)
                    eligible[j]+=int(area.sum());holes[j]+=int((r['holes']&area).sum())
        allpc=torch.cat(pieces)
        metrics=dict(candidates=stats(nvalid),outside=stats(out),box_count=stats(nbox) if nbox else [256]*4,
                     seconds=round(time.monotonic()-start,3))
        if missing:metrics['rgb_missing']=stats(missing)
        if all(eligible):metrics['hole_flat_edge']=(np.array(holes)/eligible).tolist()
        if clk:
            repeat=torch.tensor(clk.repeat[1:])
            delta=(allpc[1:][repeat]-allpc[:-1][repeat]).abs().max().item()
            metrics.update(repeated=int(repeat.sum()),max_repeat_error=delta)
            assert delta==0
            sub=sample_window(g[421:465],o[421:465],clk,441,24,origin=421)
            assert torch.equal(allpc[441:465],cam.timed(sub,1000)['cloud'])
            stream=OnlineHistory(clk)
            for k in range(26):
                frame=stream.push(g[k],o[k])
                online=cam.timed(frame,1000)
                assert torch.equal(online['cloud'],allpc[k]),k
        act,hh=st(x[idx][None],g[idx][None],o[idx][None],t[idx][None],cur_override=allpc[idx][None])
        assert torch.isfinite(act).all() and act.shape==(1,6,52)
        if level=='L0':
            metrics['max_point_abs']=float((allpc-ref0).abs().max())
            metrics['max_action_abs']=float((orig-act).abs().max())
            metrics['max_hidden_abs']=float((h-hh).abs().max())
            control=cam(g[idx],o[idx],'L0',template=st.template)['cloud']
            direct,hd=st(x[idx][None],g[idx][None],o[idx][None],t[idx][None],cur_override=control[None])
            metrics['same_batch_equal']=torch.equal(direct,orig) and torch.equal(h,hd)
            print('Regression',metrics)
            assert metrics['same_batch_equal'] and metrics['max_point_abs']<1e-5
            torch.testing.assert_close(orig,act,atol=1e-5,rtol=1e-5)
        metrics['action_shape']=list(act.shape)
        report['levels'][le]=metrics
        (base/'pipeline.json').write_text(json.dumps(report,indent=2)+'\n')
        print(le,metrics)
    report['ok']=True
    (base/'pipeline.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__': main()
