"""Robot feedback of the R3 station plus the cube pose of the real-time localizer (through the pose sidecar), for the page only.
Nothing here can start, pass or block a motion."""
import json
import select
import socket
import time

import numpy as np

import frames as f
from r3_air_station import AirStation, MS
from r3_air_check import _error

SOURCE = 'm6d'
HINT_MM, HINT_DEG = 10., 15.


class Link:
    """A second, slow connection to the sidecar: op 'pose'."""

    def __init__(self, path):
        self.path, self.sock, self.n = path, None, 0

    def get(self):
        try:
            if self.sock is None:
                self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
                self.sock.settimeout(.2)
                self.sock.connect(str(self.path))
            self.n += 1
            self.sock.send(json.dumps(dict(op='pose', id=self.n)).encode())
            end = time.monotonic()+.25
            while select.select([self.sock], [], [], max(0., end-time.monotonic()))[0]:
                data = self.sock.recv(16384)
                if not data:
                    raise ConnectionError('断开')
                out = json.loads(data)
                if out.get('id') == self.n:
                    return out
            raise TimeoutError('超时')
        except (OSError, ValueError):
            self.close()
            raise

    def close(self):
        if self.sock is not None:
            self.sock.close()
        self.sock = None


def close_evidence(row, placement, placing_ns, now):
    """Display hint only."""
    if row.get('object') is None:
        return '还没有方块位姿：'+str(row.get('air_issue') or '等待定位')
    _, _, mm, deg = _error(placement.table_cubes[0], f.mat(row['object']))
    return '方块离起始位置 %.0f mm、%.0f°' % (mm, deg) if mm > HINT_MM or deg > HINT_DEG else ''


class PoseStation(AirStation):
    def _vision(self, fb):
        from pose_frame0 import SOCK
        link, last, table = Link(SOCK), 0, self.placement.table_camera
        try:
            while not self._stop.is_set():
                view, problem = None, '等待定位'
                try:
                    r = link.get()
                    now, stamp = time.time_ns(), r.get('stamp')
                    if not r.get('ok'):
                        problem = str(r.get('error'))
                    elif r.get('calibration') != self.placement.profile_id:
                        problem = '策略进程和平台用的手眼标定不同'
                    elif r.get('bad'):
                        problem = '；'.join(r['bad'])
                    elif stamp is None:
                        problem = str(r.get('reason') or '还没有收到方块位姿')
                    elif not 0 <= now-stamp < 140*MS:
                        problem = '方块位姿已过期'
                    else:
                        view = dict(oldest_ns=int(stamp), object_stamp_ns=int(stamp), available_ns=now, camera_mode=SOURCE, object_source=SOURCE,
                                    disagreement=None, air_calibration=self.placement.fingerprint, air_epoch=0, air_issue='',
                                    object=f.pose7(table @ f.mat(np.asarray(r['camera'], float))).tolist())
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    problem = '策略进程未就绪 '+str(exc)[:60]
                with self._lock:
                    if self._stop.is_set():
                        return
                    if view is not None:
                        # The same picture again keeps its first arrival time.
                        if self._view is not None and self._view['object_stamp_ns'] == view['object_stamp_ns']:
                            view['available_ns'] = self._view['available_ns']
                        if self._view is None:
                            self._epoch += 1
                        self._stream_until = view['oldest_ns']+400*MS
                    elif self._view is not None:
                        self._epoch += 1
                    self._view, self._problem = view, '' if view is not None else problem
                self._stop.wait(.02)
        except Exception as exc:
            self._fail(exc)
        finally:
            link.close()
