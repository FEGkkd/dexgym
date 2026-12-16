"""Measure the object cube's AprilTags in the human main-camera frames of A13 (cc4365b8).
For every detected tag36h11 corner, back-project to the cube surface using the human object pose
(camera frame, same track as A13), then report face, centre, edge length and in-plane orientation
in the object frame (box 50 x 50 x 100 mm, long axis z). Also samples the face base colour.
Run: PYTHONPATH=<s0_hold_selection dir> <anyhand python> tags_human.py
"""
import glob, json
from collections import defaultdict
from pathlib import Path
import numpy as np, cv2
import screen as sc

HALF = np.array([.025, .025, .05])
c, a, h, ab, j = sc.source(13)
K = h['camera_intrinsics']; src = h['nearest_source_frame_id'][:341]; Tco = h['object_pose'][:341].astype(float)
root = Path(glob.glob('/home/ubuntu/hoi_ws/recordings/*cc4365b8')[0])/'rgb'
det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
                              cv2.aruco.DetectorParameters())
FACES = {0: '+x', 1: '-x', 2: '+y', 3: '-y', 4: '+z', 5: '-z'}


def ray_box(o, d):
    near, far, ax = -1e9, 1e9, -1
    for i in range(3):
        if abs(d[i]) < 1e-12:
            if abs(o[i]) > HALF[i]: return None
            continue
        t1, t2 = (-HALF[i]-o[i])/d[i], (HALF[i]-o[i])/d[i]
        lo = min(t1, t2)
        if lo > near: near, ax = lo, i
        far = min(far, max(t1, t2))
    if near > far or near < 0: return None
    p = o + near*d
    return p, ax*2 + (0 if p[ax] > 0 else 1)


rows = defaultdict(list)
frames = sorted(set(range(0, 341, 4)) | {0, 120, 240})
for k in frames:
    im = cv2.imread(str(root/f'{src[k]:06}.jpg')); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = det.detectMarkers(g)
    if ids is None: continue
    Tinv = np.linalg.inv(Tco[k]); o = Tinv[:3, 3]
    for cs, i in zip(corners, ids.ravel()):
        pts, faces = [], []
        for uv in cs[0]:
            d = Tinv[:3, :3] @ np.linalg.solve(K, [uv[0], uv[1], 1.]); d /= np.linalg.norm(d)
            r = ray_box(o, d)
            if r is None: break
            pts.append(r[0]); faces.append(r[1])
        if len(pts) < 4 or len(set(faces)) != 1: continue
        P = np.array(pts); f = faces[0]
        edge = np.mean([np.linalg.norm(P[n]-P[(n+1) % 4]) for n in range(4)])
        rows[int(i)].append(dict(k=k, face=FACES[f], centre=P.mean(0), corner0=P[0], corner1=P[1], edge=edge,
                                 area_px=float(cv2.contourArea(cs[0]))))
out = {}
for i, r in sorted(rows.items()):
    faces = defaultdict(int)
    for x in r: faces[x['face']] += 1
    face = max(faces, key=faces.get); rr = [x for x in r if x['face'] == face]
    big = sorted(rr, key=lambda x: -x['area_px'])[:max(3, len(rr)//2)]     # least foreshortened views
    C = np.median([x['centre'] for x in big], 0)
    # in-plane direction of tag +X edge (corner0 -> corner1 is the tag's top edge, left to right)
    e = np.median([(x['corner1']-x['corner0'])/np.linalg.norm(x['corner1']-x['corner0']) for x in big], 0)
    out[i] = dict(detections=len(r), face_votes=dict(faces), face=face, centre_mm=(C*1000).round(1).tolist(),
                  edge_mm_median=round(float(np.median([x['edge'] for x in big]))*1000, 1),
                  top_edge_dir_obj=(e/np.linalg.norm(e)).round(3).tolist(),
                  frames=[x['k'] for x in rr][:12])
# Base colour: median of pixels at face centres away from tags, at k=0
k = 0; im = cv2.imread(str(root/f'{src[k]:06}.jpg'))
cols = []
for y in np.linspace(-.02, .02, 5):
    for z in np.linspace(.0, .045, 6):          # +z half of the faces (untagged half)
        for p in ([.0251, y, z], [y, .0251, z], [-.0251, y, z], [y, -.0251, z]):
            q = Tco[k] @ np.r_[p, 1]; n = Tco[k][:3, :3] @ (np.sign(p)*(np.abs(p) > .025))
            if q[2] <= 0 or n @ q[:3] >= 0: continue
            u, v, _ = K @ q[:3] / q[2]
            cols.append(im[int(v), int(u), ::-1])
res = dict(tags=out, base_rgb_median=np.median(cols, 0).tolist() if cols else None, base_samples=len(cols),
           frames_scanned=len(frames))
print(json.dumps(res, indent=1))
json.dump(res, open(Path(__file__).with_suffix('.json'), 'w'), indent=1)
