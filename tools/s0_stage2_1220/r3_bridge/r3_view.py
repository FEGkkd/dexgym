"""Display-only IPC. No action parameters, retries, or process management."""
import json
import os
import socket
import struct
import time

def read_r3(root):
    try:
        with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as sock:
            sock.settimeout(.4)
            sock.connect(str(root/'r3-view.sock'))
            _,uid,_=struct.unpack('3i',sock.getsockopt(socket.SOL_SOCKET,socket.SO_PEERCRED,12))
            if uid!=os.getuid():raise ValueError('uid')
            with sock.makefile('rb') as stream:
                raw=stream.readline(128*1024)
        if not raw.endswith(b'\n'):raise ValueError('short snapshot')
        v=json.loads(raw)
        if (v['mode'] not in ('live','replay') or v['output_enabled'] is not False
                or v.get('online') is not True or not isinstance(v['blocked'],list)):
            raise ValueError('contract')
        age=(time.monotonic_ns()-v.pop('sampled_mono_ns'))/1e6
        if not 0<=age<=2000: raise ValueError('stale')
        v['updated_ms']=age
        if 'cloud' in v and len(v['cloud'])!=1024:raise ValueError('cloud size')
        v={k:v[k] for k in ('online','mode','updated_ms','calibration','camera','joints','policy',
                            'status','blocked','cloud','output_enabled') if k in v}
        json.dumps(v,allow_nan=False)
        return v
    except (OSError,KeyError,TypeError,ValueError,OverflowError,RecursionError,AttributeError):
        return dict(online=False,mode='offline',status='只读快照未启动或已过期，请在 Ubuntu 运行 run_r3.sh monitor',
                    blocked=[],output_enabled=False)
