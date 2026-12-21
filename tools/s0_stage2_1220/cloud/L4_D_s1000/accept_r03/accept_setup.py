"""Prepare a copied L4 bundle; never edit the original source directory."""
from pathlib import Path
import os,json,hashlib,shutil
A=Path(os.environ['A'])
D=Path(os.environ['AD'])
S=Path(os.environ['AS1'])
assert (A/'bundle').resolve() in D.resolve().parents and S.parent==D.parent
c=json.loads((Path(os.environ['OUT'])/'config.json').read_text())
src=Path(os.environ['L4_DIR']).parent
for name,h in (c['code']|c['camera']).items():
    assert hashlib.sha256((src/name).read_bytes()).hexdigest()==h,name
    if not name.endswith('/pool.py'):
        assert hashlib.sha256((D.parent/name).read_bytes()).hexdigest()==h,name
x=(src/S.name/'pool.py').read_text()
assert x.count("dict(cursor=cur.tolist()")==1
x=x.replace("dict(cursor=cur.tolist()", "dict(in_band=ok.tolist(), cursor=cur.tolist()")
x=x.replace("summ['trace'] = dict(in_band=","summ['effective_mu']=float(slot.env.domain.factors[0,0])*.7\n        summ['trace'] = dict(in_band=")
compile(x,'pool.py','exec')
(S/'pool.py').write_text(x)
for name in ['accept_l4.py','accept_w06.py']:
    fn=A/'src'/name
    compile(fn.read_text(),str(fn),'exec')
    shutil.copyfile(fn,D/name)
t=(D/'run_l4.sh').read_text().replace('|l4_probe.py|','|l4_probe.py|accept_l4.py|accept_w06.py|')
(D/'run_accept.sh').write_text(t)
print('Original bundle and run configuration verified; enabled trace masks and friction readback on evaluation copy.')
