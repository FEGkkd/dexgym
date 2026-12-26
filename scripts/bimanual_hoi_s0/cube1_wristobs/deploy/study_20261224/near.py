# which simulated friction is closest to the robot? finger loads (command minus angle, 40 joints) of the runs flying themselves, window by window; distance of the robot to every single run in units of the spread, and a likelihood of a normal fitted to every group
import numpy as np,glob,os
exec(open('/DATA/dexgym/wristobs/tmp/zs.py').read().split("sim=[]")[0]); GS={'x1':['b3_c39_x1_24','fin_c39_x1_24','fin_c39_x1_32'],'x2':['b3_c39_x2_24','fin_c39_x2_24','fin_c39_x2_32'],'x3':['b3_c39_x3_24','fin_c39_x3_24','fin_c39_x3_32'],'x1 quick':['q_kv','q_kvf','q_kv2'],'x2 all':['q_c2a'],'x3 all':['q_c3a','q_c3']}
E={}
for n,g in GS.items():
    E[n]=[]
    for x in g:
        for d in sorted(glob.glob(S+x+'/*')):
            try: h=np.load(d+'/hands.npz')['hands']
            except Exception: continue
            y=np.full((620,40),np.nan); m=min(620,len(h)); y[:m]=np.degrees(h[:m,:40]-h[:m,40:]); E[n].append(y)
    E[n]=np.array(E[n]) if E[n] else np.zeros((0,620,40))
rb=[rob[r]['cf']-rob[r]['q'] for r in 'GH']; T=[(25,150),(150,250),(250,300),(300,350),(350,380),(380,400),(400,420),(420,450),(450,500),(500,560)]
print('runs',{n:len(e) for n,e in E.items()}); print('mean distance of the robot to the runs of a group (left hand/right hand), smaller = more alike; [distance of runs inside the group to each other]')
allv=np.concatenate([e for e in E.values() if len(e)])
for a,b_ in T:
    sd=np.nanstd(np.nanmean(allv[:,a:b_],1),0)+.4; o=[]
    for n,e in E.items():
        if len(e)<6: continue
        m=np.nanmean(e[:,a:b_],1); m=m[~np.isnan(m).any(1)]; v=np.mean([r[a:b_].mean(0) for r in rb],0); z=((m-v)/sd)**2; w=((m[:,None]-m[None])/sd)**2; k=len(m); o.append('%s %.2f/%.2f [%.2f/%.2f]'%(n,np.sqrt(z[:,:20].mean(1)).mean(),np.sqrt(z[:,20:].mean(1)).mean(),np.sqrt(w[...,:20].mean(-1)).sum()/k/(k-1),np.sqrt(w[...,20:].mean(-1)).sum()/k/(k-1)))
    print('%.1f-%.1f s'%(a/50,b_/50),' | '.join(o))
