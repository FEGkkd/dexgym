"""Asks the running policy process for its status (never reset or step). usage: shadow.sh [SECONDS]"""
import json, os, socket, sys, time
s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET); s.settimeout(3); s.connect(os.environ['POSE_DRIVE_SOCK']); n = 0
def ask(op, **k):
    global n; n += 1; s.send(json.dumps(dict(k, op=op, id=n)).encode()); return json.loads(s.recv(65536))
end = time.time()+float(sys.argv[1]); r = None
while time.time() < end: r = ask('status'); p = r['pose']; print('位姿 %s 次/秒，%s ms 前，拍照到收到 %s ms，离起点 %s mm %s°' % (p['rate_hz'], p['age_ms'], p['latency_ms'], p['mm'], p['deg']), '| 阻止', r['blockers'], '| 提示', r['warnings'], flush=True); time.sleep(1.5)
