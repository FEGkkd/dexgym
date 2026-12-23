# keep_best.py [loop]: table of the milestone tests (16 fixed runs with every gap) in logs/new1_curve.txt; the best checkpoint is copied to runs/best_gaps
import json,glob,os,re,shutil,sys,time,numpy as np
W='/DATA/dexgym/wristobs/'; A=W+'code/artifacts/cube_new1/'; B=A+'runs/best_gaps/'; seen=None
def score(tag):
    R=[r for r in json.load(open(A+'sim2sim/'+tag+'/stick.json')) if r['name'].split('_')[1]=='six']; L=[]
    for r in R: L.append((r.get('result')=='end', 0. if 'error' in r else len(np.load(A+'sim2sim/'+tag+'/'+r['name']+'/hands.npz')['cube'])/50))
    return sum(x[0] for x in L),len(L),float(np.mean([x[1] for x in L]))
while True:
    T=sorted((int(m.group(1)),m.group(0)[:-5]) for f in glob.glob(W+'logs/gap[lx]_*.done') if (m:=re.search(r'gap[lx]_(\d+)\.done',f)))
    if T!=seen:
        rows=[(it,tag,*score(tag)) for it,tag in T]; best=max(rows,key=lambda r:(r[2]/r[3],r[4]))
        open(W+'logs/new1_curve.txt','w').write(''.join('%d complete %d/%d mean seconds %.1f of 14.3%s\n'%(it,c,n,s,'  <- best' if it==best[0] else '') for it,_,c,n,s in rows))
        it=best[0]; run='new1_g' if it<=21000 else 'new1_l' if it<=24000 else 'new1_m'; os.makedirs(B,exist_ok=True)
        if not os.path.exists(B+'checkpoint_%d.pt'%it):
            for e in ('.pt','.actor.pt'): shutil.copy2(A+'runs/%s/checkpoint_%d%s'%(run,it,e),B+'part'); os.replace(B+'part',B+'checkpoint_%d%s'%(it,e))
            for f in glob.glob(B+'checkpoint_*'):
                if 'checkpoint_%d.'%it not in f: os.remove(f)
        json.dump(dict(iteration=it,run=run,complete=best[2],of=best[3],mean_seconds=best[4]),open(B+'best.json','w')); seen=T
    if len(sys.argv)<2: break
    time.sleep(60)
