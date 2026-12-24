"""Stand the whole task somewhere else in front of the robot. The policy only sees things relative to the wrists and gravity, so nothing else changes.
move_task.py IN.npz OUT.npz YAW DX DY DZ [NAME]   (NAME: shown on the page instead of the run name. yaw and offsets as in the lab: frame-0 wrist centre relative to the Home wrist centre, m; -y is away from the robot. Until 2026-12-23: 180 0 0.02 0.2)"""
import sys, json, numpy as np
from scipy.spatial.transform import Rotation as Rot
OLD = (180., 0., .02, .2)


def main(src, out, *place):
    yaw, *off = map(float, place[:4]); z = dict(np.load(src, allow_pickle=False)); i = json.loads(str(z['info'])); w = z['wrist_ref'][0, :, :3].mean(0); W = z['world_from_reference']; was = i.get('placement', list(OLD))
    home = W[:3, 3]+W[:3, :3]@w-np.array(was[1:]); V = np.eye(4); V[:3, :3] = Rot.from_euler('z', yaw, degrees=True).as_matrix(); V[:3, 3] = home-V[:3, :3]@w+off
    i['placement'] = [yaw, *off]; i['run'] = place[4] if len(place) > 4 else i['run']; z['world_from_reference'] = V.astype(W.dtype); z['info'] = np.array(json.dumps(i)); np.savez(out, **z); print(out, 'placement', was, '->', i['placement'], 'moved cm', (100*(V-W)[:3, 3]).round(1).tolist())


if __name__ == '__main__': main(*sys.argv[1:])
