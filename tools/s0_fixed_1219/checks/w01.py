"""W01c / W01d implementation checks for the fixed-workspace Students S1-D and S1-A (before any training).

usage (from the tool dir): ./run.sh checks/w01.py [--quick]
writes checks/w01_results.json (every number in checks/W01_REPORT.md comes from it)."""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import model as Mo  # noqa: E402
from model import Student, CloudTemplate, voxelize, coord_channels, GRID, C_A, N_HAND  # noqa: E402

R8DIR = Path('/home/ubuntu/dexgym/tools/s0_e2e_gt16_s1_1218')
OUT = HERE / 'checks/w01_results.json'
RES = {}
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)


def put(key, val, ok=None):
    RES[key] = dict(value=val, ok=ok) if ok is not None else val
    log(key, 'OK' if ok else ('FAIL' if ok is False else ''), json.dumps(val)[:300])


def load_r8_model():
    spec = importlib.util.spec_from_file_location('model_r8', R8DIR / 'model.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def frames(n, dev, seed=0):
    """n real frames (x667, geo, obj, goal) from the R8 round-4 data (read only)."""
    z = np.load(R8DIR / 'data/r04/shard.w00.npz')
    rng = np.random.default_rng(seed)
    i = np.sort(rng.choice(len(z['k']), n, replace=False))
    T = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(dev)
    return T(z['obs'][i][:, Mo.KEEP]), T(z['geo'][i]), T(z['obj'][i]), T(z['goal'][i])


def shifted(pose, d):
    p = pose.clone()
    p[..., :3] += torch.as_tensor(d, dtype=p.dtype, device=p.device)
    return p


def make(arch, tpl, dev, teacher=None, seed=1000):
    torch.manual_seed(seed)
    st = Student(tpl, arch=arch)
    if teacher is not None:
        st.from_teacher(teacher)
    return st.to(dev).channels_last().eval()


# ------------------------------------------------------------------------------------------------ W01c
def w01c(tpl, teacher):
    dev = 'cpu'
    x, geo, obj, goal = frames(64, dev)
    # (1) isolation: move only the target -> current 7 channels identical; move only the current object -> target
    # 7 channels identical. Deterministic CPU path, augmentation off; also the full D trunk input.
    res = {}
    for arch in ('D', 'A'):
        st = make(arch, tpl.to(dev), dev, teacher)
        st.eval()
        vc0, vt0, _, _ = st.grids(geo, obj, goal)
        worst = dict(cur_when_goal_moves=0., tgt_when_obj_moves=0., tgt_changed_min=1e9, cur_changed_min=1e9)
        for d in ([.005, 0, 0], [0, -.005, 0], [0, 0, .005], [.02, .01, -.01], [.04, 0, 0]):
            vc1, vt1, _, _ = st.grids(geo, obj, shifted(goal, d))
            worst['cur_when_goal_moves'] = max(worst['cur_when_goal_moves'], float((vc1 - vc0).abs().max()))
            worst['tgt_changed_min'] = min(worst['tgt_changed_min'], float((vt1 - vt0).abs().flatten(1).amax(1).min()))
            vc2, vt2, _, _ = st.grids(geo, shifted(obj, d), goal)
            worst['tgt_when_obj_moves'] = max(worst['tgt_when_obj_moves'], float((vt2 - vt0).abs().max()))
            worst['cur_changed_min'] = min(worst['cur_changed_min'], float((vc2 - vc0).abs().flatten(1).amax(1).min()))
            if arch == 'D':  # the 17-channel trunk input itself
                coord = coord_channels(dev, torch.float32)
                for (a, b) in ((vc0, vc1), (vc0, vc2)):
                    pass
                inp = lambda vc, vt: torch.cat((vc, vt, coord.expand(len(vc), -1, -1, -1, -1)), -1)
                i0, i1, i2 = inp(vc0, vt0), inp(vc1, vt1), inp(vc2, vt2)
                worst['D_input_cur_ch_when_goal_moves'] = max(worst.get('D_input_cur_ch_when_goal_moves', 0.),
                                                             float((i1[..., :7] - i0[..., :7]).abs().max()))
                worst['D_input_tgt_ch_when_obj_moves'] = max(worst.get('D_input_tgt_ch_when_obj_moves', 0.),
                                                            float((i2[..., 7:14] - i0[..., 7:14]).abs().max()))
                worst['D_coord_ch_change'] = max(worst.get('D_coord_ch_change', 0.),
                                                 float((i1[..., 14:] - i0[..., 14:]).abs().max()),
                                                 float((i2[..., 14:] - i0[..., 14:]).abs().max()))
        ok = worst['cur_when_goal_moves'] == 0 and worst['tgt_when_obj_moves'] == 0 and \
            worst['tgt_changed_min'] > 0 and worst['cur_changed_min'] > 0
        if arch == 'D':
            ok = ok and worst['D_input_cur_ch_when_goal_moves'] == 0 and worst['D_input_tgt_ch_when_obj_moves'] == 0 \
                and worst['D_coord_ch_change'] == 0
        res[arch] = dict(worst, ok=bool(ok))
    # GPU path: the same comparison, float max difference
    g = [t.cuda() for t in (x, geo, obj, goal)]
    st = make('D', tpl.cuda(), 'cuda', teacher)
    vc0, vt0, _, _ = st.grids(*g[1:])
    vc1, vt1, _, _ = st.grids(g[1], g[2], shifted(g[3], [.005, 0, 0]))
    vc2, vt2, _, _ = st.grids(g[1], shifted(g[2], [.005, 0, 0]), g[3])
    res['gpu'] = dict(cur_when_goal_moves=float((vc1 - vc0).abs().max()),
                      tgt_when_obj_moves=float((vt2 - vt0).abs().max()))
    # CUDA index_add_ uses atomics: the per-cell means of the unchanged source may differ by float rounding only
    put('W01c.isolation', res, ok=all(v['ok'] for k, v in res.items() if k != 'gpu')
        and res['gpu']['cur_when_goal_moves'] < 1e-5 and res['gpu']['tgt_when_obj_moves'] < 1e-5)

    # (2) synthetic labelled points: known coordinates -> cell index, sub-cell offset sign, axis order, units
    c = torch.tensor(C_A)
    pts = torch.stack([c, c + torch.tensor([.005, 0, 0]), c + torch.tensor([0, .005, 0]), c + torch.tensor([0, 0, .005]),
                       c + torch.tensor([.0125, 0, 0]), c + torch.tensor([0, .0125, 0]), c + torch.tensor([0, 0, .0125]),
                       c - torch.tensor([.0125, 0, 0]),
                       torch.tensor([-.250, -.164, -.220]), torch.tensor([.2499, .1359, .1799]),
                       torch.tensor([.250, 0, 0]), torch.tensor([0, .136, 0]), torch.tensor([0, 0, .180]),
                       torch.tensor([-.2501, 0, 0])])
    u = Mo.cell_index(pts)
    idx = u.floor().long().tolist()
    sub = (u - u.floor() - .5)
    expect_idx = [[20, 12, 16], [20, 12, 16], [20, 12, 16], [20, 12, 16], [21, 12, 16], [20, 13, 16], [20, 12, 17],
                  [19, 12, 16], [0, 0, 0], [39, 23, 31]]
    ok_idx = idx[:10] == expect_idx
    ok_sub = abs(float(sub[0, 0]) + .5) < 1e-5 and abs(float(sub[1, 0]) - (-.1)) < 1e-4 and \
        abs(float(sub[2, 1]) + .1) < 1e-4 and abs(float(sub[3, 2]) + .1) < 1e-4
    pc = torch.cat((pts, torch.ones(len(pts), 3)), -1)[None]
    v, out_cnt = voxelize(pc)
    inside_expected = 10
    ok_bounds = int((v[..., 0] > 0).sum()) <= inside_expected and int(out_cnt[0]) == 4
    # same coordinate in both sources -> same cell; one-cell shift -> +1 index along that axis only
    vc, _ = voxelize(pc[:, :1])
    vt, _ = voxelize(pc[:, :1])
    same = bool(torch.equal((vc[..., 0] > 0).nonzero(), (vt[..., 0] > 0).nonzero()))
    coord = coord_channels('cpu', torch.float64)
    ok_coord = np.allclose(coord[0, 0, 0].numpy(), [-243.75 / 250, -143.75 / 150, -193.75 / 200]) and \
        np.allclose(coord[20, 12, 16].numpy(), [6.25 / 250, 6.25 / 150, 6.25 / 200])
    put('W01c.synthetic_points', dict(indices=idx, sub_x_at_c=float(sub[0, 0]), sub_x_plus5mm=float(sub[1, 0]),
                                      sub_y_plus5mm=float(sub[2, 1]), sub_z_plus5mm=float(sub[3, 2]),
                                      out_of_grid_points=int(out_cnt[0]), same_cell_both_sources=same,
                                      coord_000=coord[0, 0, 0].tolist(), coord_center=coord[20, 12, 16].tolist(),
                                      bounds_mm=[[-250, 250], [-164, 136], [-220, 180]]),
        ok=bool(ok_idx and ok_sub and ok_bounds and same and ok_coord))

    # (3) centre: the fixed grid ignores any centre argument (freeze_center = identity); inference, training-mode
    # forward without aug, warm-up (sequence) path and single-step path give the same actions
    gx, gg, go, gl = [t.cuda() for t in (x, geo, obj, goal)]
    out = {}
    for arch in ('D', 'A'):
        st = make(arch, tpl.cuda(), 'cuda', teacher)
        with torch.inference_mode():
            a0, _ = st(gx[None], gg[None], go[None], gl[None])
            a1, _ = st(gx[None], gg[None], go[None], gl[None], center=torch.randn(1, 64, 3, device='cuda'))
            # step-by-step with carried GRU state == one sequence call
            h = None
            steps = []
            for t in range(16):
                a, h = st(gx[None, t:t + 1], gg[None, t:t + 1], go[None, t:t + 1], gl[None, t:t + 1], h)
                steps.append(a)
            a2 = torch.cat(steps, 1)
            a3, _ = st(gx[None, :16], gg[None, :16], go[None, :16], gl[None, :16])
        out[arch] = dict(center_arg_maxdiff=float((a1 - a0).abs().max()),
                         stepwise_vs_sequence_maxdiff=float((a2 - a3).abs().max()))
    put('W01c.centre_and_clock', out, ok=all(v['center_arg_maxdiff'] == 0 and v['stepwise_vs_sequence_maxdiff'] < 1e-2
                                             for v in out.values()))

    # (4) inputs: Teacher 817 vs Student 667 columns; removed = object pose/twist/rel, goal object pose/twist,
    # goal_rel_object, object errors, object pose history (R8 KEEP, unchanged)
    removed = sorted(set(range(817)) - set(Mo.KEEP.tolist()))
    spans = []
    for r in removed:
        if spans and r == spans[-1][1]:
            spans[-1][1] = r + 1
        else:
            spans.append([r, r + 1])
    put('W01c.columns', dict(student=len(Mo.KEEP), teacher=817, removed_spans=spans),
        ok=len(Mo.KEEP) == 667 and spans == [[110, 143], [210, 225], [351, 369], [430, 442], [745, 817]])

    # (5) extrinsic augmentation: one translation per sequence (constant over T, |t| <= 3 mm), target untouched,
    # off at inference
    st = make('D', tpl.cuda(), 'cuda', teacher)
    gen = torch.Generator(device='cuda')
    gen.manual_seed(0)
    B, T = 256, 24
    sh = Mo.sequence_shift(B, 'cuda', gen)[:, None].expand(B, T, 3)
    mag = sh[:, 0].norm(dim=-1) * 1000
    pc = tpl.cuda().current(gg[:1].expand(4, -1, -1), go[:1].expand(4, -1))
    s4 = torch.tensor([[.001, 0, 0], [0, .002, 0], [0, 0, .003], [0, 0, 0]], device='cuda')
    vc_s, vt_s, _, _ = st.grids(gg[:1].expand(4, -1, -1), go[:1].expand(4, -1), gl[:1].expand(4, -1), shift=s4)
    vc_n, vt_n, _, _ = st.grids(gg[:1].expand(4, -1, -1), go[:1].expand(4, -1), gl[:1].expand(4, -1))
    put('W01c.extrinsic_aug', dict(mag_mm_min_med_max=[float(mag.min()), float(mag.median()), float(mag.max())],
                                   constant_over_T=bool((sh - sh[:, :1]).abs().max() == 0),
                                   target_maxdiff_gpu=float((vt_s - vt_n).abs().max()),
                                   zero_shift_maxdiff_gpu=float((vc_s[3] - vc_n[3]).abs().max()),
                                   inference_default='aug=False (no shift, no jitter, no drop)'),
        ok=bool(mag.max() <= 3.0001 and (sh - sh[:, :1]).abs().max() == 0 and (vt_s - vt_n).abs().max() < 1e-5
                and (vc_s[3] - vc_n[3]).abs().max() < 1e-5))

    # (6) training windows: never cross a segment, warm-up rows never in the loss, GRU starts from zero per window
    sys.path.insert(0, str(HERE))
    from train import Data
    data = Data(store='cpu')
    data.add_files([str(R8DIR / 'data/r04/shard.w00.npz')], 4)
    gen = torch.Generator(device='cuda')
    gen.manual_seed(1)
    bad_cross = 0
    # re-derive with the same rule: segment id of every row in the window must be constant where valid
    seg_id = torch.zeros(data.n, dtype=torch.long)
    seg_id[data.ss.unique()] = 1
    seg_id = seg_id.cumsum(0)
    gen.manual_seed(1)
    for _ in range(20):
        B_, L_ = 64, 24
        i = torch.randint(data.n, (B_,), device='cuda', generator=gen).cpu()
        at_start = (torch.rand(B_, device='cuda', generator=gen) < .15).cpu()
        ss, se = data.ss[i], data.se[i]
        i = torch.where(at_start, ss, i)
        s = torch.minimum(i, torch.maximum(ss, se - L_))
        idx = s[:, None] + torch.arange(L_)
        valid = idx < se[:, None]
        idx = torch.minimum(idx, se[:, None] - 1)
        bad_cross += int(((seg_id[idx] != seg_id[idx[:, :1]]) & valid).sum())
    put('W01c.windows', dict(cross_segment_rows=bad_cross, note='loss mask = valid & ~warm & (t>=burn | window opens '
                                                                 'the segment); h0 = zeros for every window'),
        ok=bad_cross == 0)


# ------------------------------------------------------------------------------------------------ W01d
def w01d(tpl, teacher, quick):
    dev = 'cuda'
    tpl = tpl.to(dev)
    x, geo, obj, goal = frames(8, dev, seed=3)
    st = make('D', tpl, dev, teacher)
    # (1) D input and masks: overlap / partial / separated / single-source / both empty
    g0, o0 = geo[:1], obj[:1]
    cases = dict(full_overlap=o0.clone(), partial_10mm=shifted(o0, [.010, 0, 0]),
                 partial_20mm=shifted(o0, [.020, .010, 0]), separated_120mm=shifted(o0, [.12, 0, 0]))
    rows = {}
    for name, gl in cases.items():
        vc, vt, _, _ = st.grids(g0, o0, gl)
        alone_c, _ = voxelize(tpl.current(g0, o0))
        alone_t, _ = voxelize(tpl.target(gl))
        lv = st.vis.masks(vc, vt)
        both = (vc[..., 0] > 0) & (vt[..., 0] > 0)
        # reference OR-downsampling by explicit reshape
        ref = []
        m = torch.stack((vc[..., 0] > 0, vt[..., 0] > 0), 1)
        for _ in range(3):
            M_, C_, X, Y, Z = m.shape
            m = m.view(M_, C_, X // 2, 2, Y // 2, 2, Z // 2, 2).any(7).any(5).any(3)
            ref.append(m)
        rows[name] = dict(cur_cells=int((vc[..., 0] > 0).sum()), tgt_cells=int((vt[..., 0] > 0).sum()),
                          shared_cells=int(both.sum()),
                          cur_vs_alone_maxdiff=float((vc - alone_c).abs().max()),
                          tgt_vs_alone_maxdiff=float((vt - alone_t).abs().max()),
                          mask_x2=[int(lv[1][0, 0].sum()), int(lv[1][0, 1].sum())],
                          mask_x4=[int(lv[2][0, 0].sum()), int(lv[2][0, 1].sum())],
                          mask_x8=[int(lv[3][0, 0].sum()), int(lv[3][0, 1].sum())],
                          mask_matches_reference=all(bool(torch.equal(lv[k + 1].bool(), ref[k])) for k in range(3)))
    # single source / both empty
    far = torch.full_like(tpl.target(goal[:1]), 0.)
    far[..., :3] = 1e3
    vc, vt, _, _ = st.grids(g0, o0, goal[:1], tgt_override=far)
    v_tgt_empty = st.encode(vc, vt)
    vc2, vt2, _, _ = st.grids(g0, o0, goal[:1], cur_override=torch.cat((far, far, far, far), 1))
    v_cur_empty = st.encode(vc2, vt2)
    vc3, vt3, _, _ = st.grids(g0, o0, goal[:1], cur_override=torch.cat((far, far, far, far), 1), tgt_override=far)
    v_both = st.encode(vc3, vt3)
    rows['target_empty'] = dict(tgt_cells=int((vt[..., 0] > 0).sum()), finite=bool(torch.isfinite(v_tgt_empty).all()))
    rows['current_empty'] = dict(cur_cells=int((vc2[..., 0] > 0).sum()), finite=bool(torch.isfinite(v_cur_empty).all()))
    rows['both_empty'] = dict(visual_abs_max=float(v_both.detach().abs().max()))
    ok = all(r.get('cur_vs_alone_maxdiff', 0) < 1e-5 and r.get('tgt_vs_alone_maxdiff', 0) < 1e-5
             and r.get('mask_matches_reference', True)
             for r in rows.values()) and rows['both_empty']['visual_abs_max'] == 0 and \
        rows['target_empty']['finite'] and rows['current_empty']['finite']
    put('W01d.D_inputs_masks', rows, ok=bool(ok))

    # occupancy at 4x / 8x on real frames: current mask == union mask fraction, target active cells
    xs, gs, os_, gls = frames(2048, dev, seed=5)
    vc, vt, _, _ = st.grids(gs, os_, gls)
    lv = st.vis.masks(vc, vt)
    occ = {}
    for k, name in ((2, 'x4'), (3, 'x8')):
        cm, tm = lv[k][:, 0].bool(), lv[k][:, 1].bool()
        occ[name] = dict(cur_eq_union=float(((cm | tm) == cm).flatten(1).all(1).float().mean()),
                         tgt_active_median=float(tm.flatten(1).sum(1).float().median()),
                         cur_active_median=float(cm.flatten(1).sum(1).float().median()))
    occ['x1'] = dict(cur_cells_median=float((vc[..., 0] > 0).flatten(1).sum(1).float().median()),
                     tgt_cells_median=float((vt[..., 0] > 0).flatten(1).sum(1).float().median()))
    put('W01d.D_occupancy_real_frames', occ)

    # (2) pooling: negative activations, empty cells, empty group, zero denominators
    feat = -torch.rand(3, 4, 5, 3, 4, device=dev) - .5
    mask = torch.zeros(3, 5, 3, 4, device=dev)
    mask[0, 1, 1, 1] = 1
    mask[0, 2, 2, 3] = 1
    p = Mo.EarlyFusionD.pool(feat, mask)
    exp_max = torch.maximum(feat[0, :, 1, 1, 1], feat[0, :, 2, 2, 3])
    exp_mean = (feat[0, :, 1, 1, 1] + feat[0, :, 2, 2, 3]) / 2
    put('W01d.D_pooling', dict(neg_max_ok=bool(torch.allclose(p[0, :4], exp_max)),
                               mean_ok=bool(torch.allclose(p[0, 4:], exp_mean)),
                               empty_group_zero=bool((p[1:] == 0).all()), finite=bool(torch.isfinite(p).all())),
        ok=bool(torch.allclose(p[0, :4], exp_max) and torch.allclose(p[0, 4:], exp_mean) and (p[1:] == 0).all()))

    # (2b) the training path (chunked, checkpointed, voxelisation inside the chunk) equals grids() + encode()
    eq = {}
    for arch in ('D', 'A'):
        sa = make(arch, tpl, dev, teacher)
        pc_ = tpl.current(gs[:2500], os_[:2500])
        tg_ = tpl.target(gls[:2500])
        with torch.no_grad():
            f_ref = sa.encode(*sa.grids(gs[:2500], os_[:2500], gls[:2500])[:2])
            f_ch = sa.encode_points(pc_, None, tg_)
            kp = torch.rand(pc_.shape[:2], device=dev, generator=torch.Generator(device=dev).manual_seed(3)) > .2
            vck, _ = voxelize(pc_, kp)
            vtk, _ = voxelize(tg_)
            f_refk = sa.encode(vck, vtk)
            f_chk = sa.encode_points(pc_, kp, tg_)
            # the space-to-depth buffer itself, rearranged back to (M,X,Y,Z,14), equals the two standard grids
            s2d = Mo.voxelize_pair_s2d(pc_[:300], kp[:300], tg_[:300])
            X, Y, Z = GRID
            back = s2d.view(300, X // 2, Y // 2, Z // 2, 2, 2, 2, 14).permute(0, 1, 4, 2, 5, 3, 6, 7).reshape(300, X, Y, Z, 14)
            s2d_diff = float(torch.maximum((back[..., :7] - vck[:300]).abs().max(), (back[..., 7:] - vtk[:300]).abs().max()))
        sa.train()
        f_tr = sa.encode_points(pc_, None, tg_)
        f_tr.float().sum().backward()
        eq[arch] = dict(no_grad_chunked=float((f_ch - f_ref).abs().max()), train_ckpt=float((f_tr.detach() - f_ref).abs().max()),
                        with_drop_mask=float((f_chk - f_refk).abs().max()), s2d_buffer_vs_grids=s2d_diff,
                        feature_abs_mean=float(f_ref.abs().mean()))
    put('W01d.chunked_path', eq, ok=all(v['no_grad_chunked'] < 2e-2 and v['train_ckpt'] < 2e-2 and v['with_drop_mask'] < 2e-2
                                        and v['s2d_buffer_vs_grids'] < 1e-5 for v in eq.values()))

    # (3) per-frame readout: permuting the frames permutes the features (no pooling across frames)
    out = {}
    for arch in ('D', 'A'):
        sa = make(arch, tpl, dev, teacher)
        with torch.inference_mode():
            vc, vt, _, _ = sa.grids(gs[:64], os_[:64], gls[:64])
            perm = torch.randperm(64, device=dev)
            f0 = sa.encode(vc, vt)
            f1 = sa.encode(vc[perm], vt[perm])
            f2 = sa.encode(vc[:1], vt[:1])
        out[arch] = dict(perm_maxdiff=float((f1 - f0[perm]).abs().max()), single_vs_batch=float((f2 - f0[:1]).abs().max()))
    put('W01d.per_frame', out, ok=all(v['perm_maxdiff'] < 2e-2 and v['single_vs_batch'] < 2e-2 for v in out.values()))

    # (4) A sizes and parameter counts
    sa = make('A', tpl, dev, teacher)
    vc, vt, _, _ = sa.grids(gs[:2], os_[:2], gls[:2])
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        a = sa.vis.cur(vc.bfloat16()).permute(0, 4, 1, 2, 3)
        b = sa.vis.tgt(vt.bfloat16()).permute(0, 4, 1, 2, 3)
        tr = st.vis.trunk(torch.cat((vc, vt, coord_channels(dev, torch.float32).expand(2, -1, -1, -1, -1)), -1)
                          .bfloat16()).permute(0, 4, 1, 2, 3)
    r8 = load_r8_model()
    ck8 = torch.load(R8DIR / 'rounds/r08.student.pt', map_location='cpu', weights_only=False)
    s8 = r8.Student(r8.CloudTemplate(**ck8['template']))
    cnt = lambda m: sum(p.numel() for p in m.parameters())
    sizes = dict(A_cur_end=list(a.shape[1:]), A_tgt_end=list(b.shape[1:]), D_trunk_end=list(tr.shape[1:]),
                 A_cur_head_w=sa.vis.cur_head[1].weight.numel(), A_tgt_head_w=sa.vis.tgt_head[1].weight.numel(),
                 D_head_w=st.vis.head[0].weight.numel(),
                 params=dict(D_total=cnt(st), D_visual=cnt(st.vis), A_total=cnt(sa), A_visual=cnt(sa.vis),
                             R8_total=cnt(s8), R8_visual=cnt(s8.cur) + cnt(s8.tgt)))
    put('W01d.sizes', sizes, ok=sizes['A_cur_end'] == [192, 5, 3, 4] and sizes['A_tgt_end'] == [192, 5, 3, 4]
        and sizes['A_tgt_head_w'] == 1843200 and sizes['D_head_w'] == 491520 and sizes['D_trunk_end'] == [256, 5, 3, 4])

    # (5) offsets and far interactions on an untrained-visual Student (wiring only): object vs target at centre
    # distance 0/5/10/20/40 mm along x; +-5 mm per axis on the object, the target and both; mixed difference
    # F(C',G') - F(C',G) - F(C,G') + F(C,G) for the pre-pooling trunk (D), the 480-d feature and the action
    inter = {}
    for arch in ('D', 'A'):
        sa = make(arch, tpl, dev, teacher)
        # make the projection non-zero so that the action depends on the visual path (wiring check only)
        torch.manual_seed(7)
        with torch.no_grad():
            sa.proj.weight.normal_(0, .02)
        rows = []
        x1, g1, o1 = x[:1], geo[:1], obj[:1]
        with torch.inference_mode():
            for dist in (0., .005, .010, .020, .040):
                gl = shifted(o1, [dist, 0, 0])
                for ax in range(3):
                    for sgn in (1, -1):
                        d = [0., 0., 0.]
                        d[ax] = .005 * sgn

                        def F_(oo, gg_):
                            vc, vt, _, _ = sa.grids(g1, oo, gg_)
                            v, tr_, mf = sa.encode(vc, vt, return_trunk=True)
                            a_, _ = sa(x1[None], g1[None], oo[None], gg_[None])
                            t_ = tr_.float() if arch == 'D' else torch.cat((tr_[0].float().flatten(1),
                                                                            tr_[1].float().flatten(1)), 1)
                            return t_.flatten(), v.flatten(), a_.flatten(), vc, vt
                        C, G = o1, gl
                        Cp, Gp = shifted(o1, d), shifted(gl, d)
                        f00, f10, f01, f11 = F_(C, G), F_(Cp, G), F_(C, Gp), F_(Cp, Gp)
                        rr = dict(dist_mm=dist * 1000, axis='xyz'[ax], sign=sgn)
                        for j, nm in enumerate(('trunk', 'visual', 'action')):
                            rr[f'{nm}_obj'] = float((f10[j] - f00[j]).norm())
                            rr[f'{nm}_tgt'] = float((f01[j] - f00[j]).norm())
                            rr[f'{nm}_both'] = float((f11[j] - f00[j]).norm())
                            rr[f'{nm}_mixed'] = float((f11[j] - f10[j] - f01[j] + f00[j]).norm())
                        rr['cur_cells_changed'] = int(((f10[3][..., 0] > 0) != (f00[3][..., 0] > 0)).sum())
                        rr['tgt_cells_changed'] = int(((f01[4][..., 0] > 0) != (f00[4][..., 0] > 0)).sum())
                        rr['repeat_noise_action'] = float((F_(C, G)[2] - f00[2]).norm())
                        rows.append(rr)
        inter[arch] = rows
    summ = {}
    for arch, rows in inter.items():
        s = {}
        for dist in (0., 5., 10., 20., 40.):
            rs = [r for r in rows if abs(r['dist_mm'] - dist) < 1e-6]
            s[f'{dist:.0f}mm'] = {k: float(np.median([r[k] for r in rs])) for k in rs[0]
                                  if k.endswith(('_obj', '_tgt', '_mixed'))}
        summ[arch] = s
    put('W01d.interaction_summary', summ)
    RES['W01d.interaction_rows'] = inter

    # (6) gradients: a few action-fitting steps on real windows; the zero-initialised projection must move after
    # step 1, then both visual input routes must receive gradient
    from train import Data, make_opt
    data = Data(store='cpu')
    data.add_files([str(R8DIR / 'data/r04/shard.w00.npz')], 4)
    gr = {}
    for arch in ('D', 'A'):
        sa = make(arch, tpl, dev, teacher)
        sa.train()
        opt = make_opt(sa, 3e-4, .2)
        gen = torch.Generator(device=dev)
        gen.manual_seed(0)
        info = {}
        for it in range(3):
            b, mask = data.batch(16, 24, 8, gen)
            if arch == 'D':
                # gradient w.r.t. the voxel inputs of each source (via a hook on the trunk input)
                vc, vt, _, _ = sa.grids(b['geo'].flatten(0, 1), b['obj'].flatten(0, 1), b['goal'].flatten(0, 1))
                vc.requires_grad_(True)
                vt.requires_grad_(True)
                sa.encode_points = lambda *a_, **k_: sa.encode(vc, vt, inner_ckpt=False)
                act, _ = sa(b['x'], b['geo'], b['obj'], b['goal'])
                del sa.encode_points
            else:
                act, _ = sa(b['x'], b['geo'], b['obj'], b['goal'], aug=True, gen=gen)
            loss = ((((act - b['a_t']) ** 2).mean(-1)) * mask).sum() / mask.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if arch == 'D':
                info[f'step{it}'] = dict(loss=float(loss.detach()), grad_cur_input=float(vc.grad.abs().sum()),
                                         grad_tgt_input=float(vt.grad.abs().sum()),
                                         grad_trunk_first=float(sa.vis.body[0].lin.weight.grad.abs().sum()),
                                         grad_proj=float(sa.proj.weight.grad.abs().sum()))
            else:
                info[f'step{it}'] = dict(loss=float(loss.detach()), grad_cur_conv=float(sa.vis.cur[0].lin.weight.grad.abs().sum()),
                                         grad_tgt_conv=float(sa.vis.tgt[0].lin.weight.grad.abs().sum()),
                                         grad_proj=float(sa.proj.weight.grad.abs().sum()))
            finite = all(torch.isfinite(p.grad).all() for p in sa.parameters() if p.grad is not None)
            info[f'step{it}']['finite'] = bool(finite)
            opt.step()
        gr[arch] = info
    okg = all(v['step2'][k] > 0 for v in gr.values() for k in v['step2'] if k.startswith('grad'))
    put('W01d.gradients', gr, ok=bool(okg and all(s['finite'] for v in gr.values() for s in v.values())))

    # (7) training memory / throughput (same windows, same GPU, bf16, activation checkpointing as in training) and
    # batch-1 cloud-to-action latency (template -> voxels -> CNN -> pooling -> fusion -> GRU -> head)
    perf = {}
    r8m = load_r8_model()
    batches = (256, 416, 480) if not quick else (256,)
    for arch in ('R8', 'D', 'A'):
        if arch == 'R8':
            torch.manual_seed(1000)
            sa = r8m.Student(r8m.CloudTemplate(**ck8['template'])).from_teacher(teacher).to(dev)
            sa.cur.to(memory_format=torch.channels_last_3d)
            sa.tgt.to(memory_format=torch.channels_last_3d)
        else:
            sa = make(arch, tpl, dev, teacher)
        sa.train()
        opt = make_opt(sa, 3e-4, .2)
        gen = torch.Generator(device=dev)
        gen.manual_seed(0)
        pa = {}
        for B in batches:
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            try:
                times = []
                torch.cuda.reset_peak_memory_stats()
                for it in range(8):
                    b, mask = data.batch(B, 24, 8, gen)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    act, _ = sa(b['x'], b['geo'], b['obj'], b['goal'], aug=True, gen=gen)
                    loss = ((((act - b['a_t']) ** 2).mean(-1)) * mask).sum() / mask.sum()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(sa.parameters(), 1.)
                    opt.step()
                    torch.cuda.synchronize()
                    times.append(time.perf_counter() - t0)
                st_ = float(np.median(times[3:]))
                pa[B] = dict(peak_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2), sec_step=round(st_, 4),
                             frames_per_sec=round(B * 24 / st_))
            except torch.OutOfMemoryError:
                pa[B] = 'OOM'
            del opt
            opt = make_opt(sa, 3e-4, .2)
        sa.eval()
        lat = []
        h = None
        with torch.inference_mode():
            for it in range(300 if not quick else 60):
                k = it % len(gs)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                a_, h = sa(xs[k:k + 1, None], gs[k:k + 1, None], os_[k:k + 1, None], gls[k:k + 1, None], h)
                a_.float().cpu()
                lat.append(time.perf_counter() - t0)
        lat = np.array(lat[50 if not quick else 10:]) * 1000
        pa['batch1_latency_ms'] = dict(p50=round(float(np.percentile(lat, 50)), 3),
                                       p95=round(float(np.percentile(lat, 95)), 3))
        perf[arch] = pa
        del sa, opt
        torch.cuda.empty_cache()
    put('W01d.performance', perf)


def main():
    import simcore as sc
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    quick = '--quick' in sys.argv
    ck8 = torch.load(R8DIR / 'rounds/r08.student.pt', map_location='cpu', weights_only=False)
    tpl = CloudTemplate(**ck8['template'])
    teacher = sc.teacher()
    RES['meta'] = dict(time=time.strftime('%Y-%m-%d %H:%M:%S'), torch=torch.__version__,
                       gpu=torch.cuda.get_device_name(0), template='r08.student.pt template (seed 1217)',
                       data='R8 data/r04/shard.w00.npz (read only)')
    w01c(tpl, teacher)
    w01d(tpl, teacher, quick)
    oks = {k: v['ok'] for k, v in RES.items() if isinstance(v, dict) and 'ok' in v}
    RES['all_ok'] = all(oks.values())
    RES['oks'] = oks
    OUT.write_text(json.dumps(RES, indent=1))
    log('ALL OK' if RES['all_ok'] else 'SOME CHECKS FAILED', oks)


if __name__ == '__main__':
    main()
