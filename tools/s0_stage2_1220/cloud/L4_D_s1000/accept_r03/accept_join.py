"""Reassemble byte-verified pieces of the same busy evaluation from transport archives."""
import tarfile,hashlib
from pathlib import Path
names=['busy_E2','busy_REPEAT','busy_E3']
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def expected(n):return Path(n+'.sha256').read_text().split()[0]
dest=Path('busy.tar.xz')
if not dest.exists():
    tmp=Path('busy.join.part')
    with tarfile.open(tmp,'w:xz',preset=3) as out:
        for name in names:
            p=Path(name+'.tar.xz')
            assert sha(p)==expected(name)
            with tarfile.open(p,'r:xz') as src:
                files=src.getmembers()
                assert len(files)==1 and files[0].isfile()
                m=files[0]
                assert m.name=='raw/'+name.split('_')[1]+'_busy.json'
                out.addfile(m,src.extractfile(m))
    print('joined',sha(tmp))
    assert sha(tmp)==expected('busy')
    tmp.replace(dest)
assert sha(dest)==expected('busy')
print('busy SHA256 ok')
