exec(open('fit7.py').read().split("if __name__")[0]); meta=json.load(open('/home/ubuntu/.local/state/dex-sim2real/pose_runs/20261224T130614/meta.json')); X=np.array(json.load(open(f'/home/ubuntu/hoi_ws/calibrations/d435_robot/profiles/{meta["calibration"]}/calibration.json'))['T_simworld_camera'])[:3,:3]
NV={h:np.load('nail_20261224T130614'+s+'.npy') for h,s in enumerate('lr')}
def fitn(rw,wn,pr=.15,free=np.ones(6)>0):
    def res(xf):
        x=np.zeros(15); x[9:]=xf; o=[]
        for r in rw: d=dist(x,r); f=FO[min(r[0]+1,713)]; o+=[np.minimum(0,d+2.),np.where(f>.5,np.tanh(np.maximum(d+1,0)/5)*2.5,0)]
        if wn:
            for h in (0,1): v=NV[h]; v=v[v[:,0]<600]; o.append(wn*((X[:,:2].T@xf[3*h:3*h+3])[None]-v[:,1:3]).ravel()*np.sqrt(len(rw)/len(v)/2))
        return np.r_[np.concatenate(o),pr*xf*np.sqrt(len(rw)/40)]
    x=np.zeros(15); x[9:]=least_squares(res,np.zeros(6),loss='soft_l1').x; return x
ins=np.r_[np.zeros(9),inst]; sel={'old 0-4':sum((RW[r] for r in old),[]),'new 0-7':rows(new,350),'new 7-10.5':rows(new,525,350)}
def show(n,x): print('%-26s'%n,'left',x[9:12].round(1),'right',x[12:].round(1),'| in camera axes (right, down, depth) left',(X.T@x[9:12]).round(1),'right',(X.T@x[12:]).round(1),'|',{k:'%.1f/%.2f/%.0f'%cost(x,v) for k,v in sel.items()})
show('installed',ins)
for wn in (0,.3,1,2): show(f'contacts + nails x{wn}',fitn(sum(RW.values(),[]),wn))
for wn in (0,1): show(f'only new runs, nails x{wn}',fitn(sel['new 0-7']+sel['new 7-10.5'],wn)); show(f'only 7-10.5 s, nails x{wn}',fitn(sel['new 7-10.5'],wn)); show(f'only 0-4 s, nails x{wn}',fitn(sel['old 0-4']+rows(new,200),wn))
for h in (0,1): v=NV[h]; print('LR'[h],'nail minus uncorrected model, picture mm',np.median(v[:,1:3],0).round(1),'needed by installed',(X[:,:2].T@inst[3*h:3*h+3]).round(1))
