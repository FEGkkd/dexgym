"""Archive only completed immutable evaluation data. No checkpoint writes."""
import hashlib,json,tarfile,sys,time
from pathlib import Path
a=Path(__file__).resolve().parent.parent
def dump(stem,folder,names):
    path=a/(stem+'.tar.xz')
    if not path.is_file():
        temp=path.with_suffix('.part')
        with tarfile.open(temp,'w:xz',preset=3) as tar:
            for name in names:
                p=a/folder/name
                assert p.is_file() and not p.is_symlink()
                tar.add(p,arcname=folder+'/'+name,recursive=False)
        temp.replace(path)
    h=hashlib.sha256(path.read_bytes()).hexdigest()
    (a/(stem+'.sha256')).write_text(h+'  '+path.name+'\n')
    print(time.strftime('%T'),path.name,path.stat().st_size,h,flush=True)
if __name__=='__main__':
    for p in sys.argv[1:]:
        if p=='lock':
            dump(p,'raw',['protocol.json']+['jobs_'+n+'.json' for n in ('teacher','normal','busy','load')])
        elif p=='w06':
            dump(p,'w06',['bank.json','plan.json','forks.json','cases.json','summary.json'])
        else:
            assert p in ('teacher','normal','busy','load')
            files=['E2','REPEAT']+([] if p=='teacher' else ['E3'])
            dump(p,'raw',[k+'_'+p+'.json' for k in files])
