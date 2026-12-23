"""Read only, live topics: what the policy sidecar sees now (joints, cube pose, blockers) and, with --steps, what it would command.
usage: shadow.sh [SECONDS] [--steps]. Own socket and own run directory; nothing is sent to the robot."""
import json, os, socket, sys, time
import numpy as np
s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET); s.settimeout(3); s.connect(os.environ['POSE_DRIVE_SOCK']); n = 0
def ask(op, **k):
    global n; n += 1; s.send(json.dumps(dict(k, op=op, id=n)).encode()); return json.loads(s.recv(65536))
time.sleep(2.5); end = time.time()+float(sys.argv[1]); r = None
while time.time() < end: r = ask('status'); p = r['pose']; print('位姿 %s 次/秒，%s ms 前，拍照到收到 %s ms，离起点 %s mm %s°' % (p['rate_hz'], p['age_ms'], p['latency_ms'], p['mm'], p['deg']), '| 阻止', r['blockers'], '| 提示', r['warnings'], flush=True); time.sleep(1.5)
if '--steps' in sys.argv:
    q = ask('reset', fingers=None, start=0); print('reset', q); ms = []; t = time.monotonic()
    while q['ok'] and len(ms) < 100:
        q = ask('step'); t += .02; time.sleep(max(0, t-time.monotonic())); ms.append(q.get('total_ms'))
        if not q['ok']: print('停在第', len(ms), '拍：', q['error'])
    if ms and ms[-1]: print('推理', len(ms), '拍，毫秒 中位/最大', np.round([np.median(ms), max(ms)], 2))
