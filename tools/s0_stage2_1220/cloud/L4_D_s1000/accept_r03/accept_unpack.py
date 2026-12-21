"""Verify and unpack the cloud's raw result archives, never touching training files."""
import hashlib,sys,tarfile
from pathlib import Path
base=Path.cwd()
for stem in sys.argv[1:]:
    assert stem in ('teacher','normal','busy','load','lock','w06','busy_E2','busy_E3','busy_REPEAT')
    src=base/(stem+'.tar.xz')
    expected=(base/(stem+'.sha256')).read_text().split()[0]
    if hashlib.sha256(src.read_bytes()).hexdigest()!=expected:raise ValueError(stem+' checksum mismatch')
    with tarfile.open(src,'r:xz') as f:
        for info in f.getmembers():
            name=Path(info.name)
            if len(name.parts)!=2 or name.parts[0]!=('w06' if stem=='w06' else 'raw') or not info.isfile() or name.suffix!='.json':
                raise ValueError(info.name)
            dest=base/name
            if base.resolve() not in dest.resolve().parents:raise ValueError(dest)
            dest.parent.mkdir(exist_ok=True)
            b=f.extractfile(info).read()
            if dest.exists():
                if b!=dest.read_bytes():raise ValueError(str(dest)+' already contains different data')
            else:
                with dest.open('xb') as fp:fp.write(b)
    print(stem,expected,'ok')
