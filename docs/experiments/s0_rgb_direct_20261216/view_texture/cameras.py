"""Put the three cameras into the A13 (sim world) frame and compare them.

H  human main camera, cc4365b8 RGB (colour optical frame). Its A13 pose is solved per frame
   from the human object track (camera frame) and the A13 reference object pose (same source frame).
S  current sim robot render camera T0 (render.py / render_dual.py).
R  real robot front D435 per the active station calibration: colour camera
   T_rgb_a13 = d2c_corr @ T_camera_a13 (solo.depth.calibrated_input), and the physical depth
   sensor inv(d2c) @ T_rgb_a13 (no depth correction).
Run: PYTHONPATH=<s0_hold_selection dir> <anyhand python> cameras.py
"""
import json, sys
from pathlib import Path
import numpy as np
import screen as sc

HOME = Path.home()
OUT = Path(__file__).resolve().parent
T0 = np.array([[-0.958466999, -0.284728055, 0.016461132, -0.1498585704],
               [-0.178117817, 0.552515248, -0.814248717, -0.0605976163],
               [0.222744417, -0.783362514, -0.580282746, 0.682763663],
               [0, 0, 0, 1]])


def qmat(q):  # xyzw
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def ang(Ra, Rb=np.eye(3)):
    c = (np.trace(Ra @ Rb.T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def axis_angle(Rm):
    a = np.radians(ang(Rm))
    v = np.array([Rm[2, 1]-Rm[1, 2], Rm[0, 2]-Rm[2, 0], Rm[1, 0]-Rm[0, 1]])
    if np.sin(a) > 1e-6:
        return v / (2*np.sin(a))
    w, V = np.linalg.eigh((Rm + Rm.T) / 2)
    return V[:, -1]


def pose(T, kind):
    """camera centre and optical axis in A13 (T maps A13 -> camera)."""
    Rm, t = T[:3, :3], T[:3, 3]
    return -Rm.T @ t, Rm.T @ np.array([0, 0, 1.]), Rm.T @ np.array([1., 0, 0])


def main():
    c, a, h, ab, j = sc.source(13)
    z = np.load(HOME/'dexgym/tools/s0_rgb_qz_20261216/data/traj.npz')
    o = z['object_pose_ref']                      # (341,7) xyzw, A13
    n = len(o)
    Tc_obj = h['object_pose'][:n].astype(float)   # human object in camera
    ok = h['pose_available'][:n] & h['geometry_proxy_pass'][:n]   # quality_verified is 0 for all 341
    Ts = []
    for k in range(n):
        Ta = np.eye(4); Ta[:3, :3] = qmat(o[k, 3:]); Ta[:3, 3] = o[k, :3]
        Ts.append(Tc_obj[k] @ np.linalg.inv(Ta))   # A13 -> human camera
    Ts = np.array(Ts)
    # robust mean rotation (chordal) and translation over verified frames
    U, _, Vt = np.linalg.svd(Ts[ok, :3, :3].sum(0)); Rh = U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt
    th = np.median(Ts[ok, :3, 3], 0)
    TH = np.eye(4); TH[:3, :3] = Rh; TH[:3, 3] = th
    spread_rot = [ang(T[:3, :3], Rh) for T in Ts[ok]]
    spread_pos = [float(np.linalg.norm(-T[:3, :3].T @ T[:3, 3] - (-Rh.T @ th))*1000) for T in Ts[ok]]

    cfg = json.loads((HOME/'hoi_ws/recordings/20261203T113952.960823Z-cc4365b8/calibration.json').read_text())
    link = cfg['depth_to_rgb']
    d2c = np.eye(4); d2c[:3, :3] = link['rotation_matrix']; d2c[:3, 3] = link['translation_m']
    pid = json.loads((HOME/'hoi_ws/calibrations/depth_correction/active.json').read_text())['profile_id']
    corr = json.loads((HOME/f'hoi_ws/calibrations/depth_correction/profiles/{pid}/calibration.json').read_text())
    d2c_corr = d2c.copy(); d2c_corr[:3, :3] = d2c[:3, :3] @ np.array(corr['cameras']['primary']['R_corr'])
    TR_rgb = d2c_corr @ T0
    TR_depth = np.linalg.inv(d2c) @ TR_rgb
    cams = {'H_human_rgb_cc4365b8': TH, 'S_sim_T0': T0, 'R_robot_rgb': TR_rgb, 'R_robot_depth_raw': TR_depth}
    ks = [0, 120, 240, 340]
    rows = {}
    for name, T in cams.items():
        p, f, x = pose(T, name)
        d = {'position_mm': (p*1000).round(1).tolist(), 'view_dir': f.round(4).tolist(),
             'down_dir_in_a13': (T[:3, :3].T @ np.array([0, 1., 0])).round(4).tolist(),
             'elevation_deg_below_horizontal': round(float(np.degrees(np.arcsin(-f[2]))), 2)}
        for k in ks:
            q = T[:3, :3] @ o[k, :3] + T[:3, 3]
            d[f'k{k}'] = {'range_mm': round(float(np.linalg.norm(q))*1000, 1), 'depth_mm': round(float(q[2])*1000, 1),
                          'off_axis_deg': round(float(np.degrees(np.arccos(q[2]/np.linalg.norm(q)))), 2)}
        rows[name] = d
    pairs = {}
    names = list(cams)
    for i in range(len(names)):
        for jn in names[i+1:]:
            A_, B_ = cams[names[i]], cams[jn]
            Rrel = B_[:3, :3] @ A_[:3, :3].T   # rotation taking A camera axes to B (in camera terms)
            pa, fa, _ = pose(A_, ''); pb, fb, _ = pose(B_, '')
            view = [float(np.degrees(np.arccos(np.clip(fa @ fb, -1, 1))))]
            # sight-line angle to the object centre at k (what changes the visible face set)
            los = []
            for k in ks:
                va = o[k, :3]-pa; vb = o[k, :3]-pb
                los.append(round(float(np.degrees(np.arccos(va @ vb/np.linalg.norm(va)/np.linalg.norm(vb)))), 2))
            pairs[f'{names[i]} -> {jn}'] = {
                'rotation_deg': round(ang(Rrel), 2), 'rotation_axis_a13': (A_[:3, :3].T @ axis_angle(Rrel)).round(3).tolist(),
                'optical_axis_angle_deg': round(view[0], 2),
                'centre_shift_mm': ((pb-pa)*1000).round(1).tolist(), 'centre_distance_mm': round(float(np.linalg.norm(pb-pa))*1000, 1),
                'sightline_to_object_deg_k0_120_240_340': los}
    # The earlier 164.5 deg number: object-in-camera rotation difference between S and H.
    old = [ang(T0[:3, :3] @ qmat(o[k, 3:]), Tc_obj[k, :3, :3]) for k in ks]
    res = dict(n_frames=int(n), verified_frames=int(ok.sum()),
               human_extrinsic_consistency=dict(rot_deg_p50=float(np.median(spread_rot)), rot_deg_p95=float(np.percentile(spread_rot, 95)),
                                               rot_deg_max=float(np.max(spread_rot)), centre_mm_p50=float(np.median(spread_pos)),
                                               centre_mm_p95=float(np.percentile(spread_pos, 95)), centre_mm_max=float(np.max(spread_pos))),
               old_164_check_deg=[round(v, 2) for v in old],
               T_a13_to_camera={k: v.round(9).tolist() for k, v in cams.items()},
               cameras=rows, pairs=pairs,
               profiles=dict(table_world=json.loads((HOME/'hoi_ws/calibrations/table_world/active.json').read_text())['profile_id'],
                             depth_correction=pid, serial=cfg['device']['serial_number']))
    (OUT/'cameras.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: res[k] for k in ('human_extrinsic_consistency', 'old_164_check_deg')}, indent=1))
    for k, v in rows.items(): print(k, v['position_mm'], v['view_dir'], v['elevation_deg_below_horizontal'], v['k0'], v['k240'])
    for k, v in pairs.items(): print(k, v)


main()
