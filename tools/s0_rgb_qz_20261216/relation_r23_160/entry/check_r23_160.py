"""Static checks for the R23@160 switch (no training).
a. 160 render: batch isolation (each image rendered alone == rendered inside a batch of all 341 frames),
   comparison with the 224 render area-downsampled to 160, tag decodes; same tests on the unfixed
   renderer (literal 223) to show they catch the overflow.
b. Human bank (r18.ts on the 160 recrops) vs robot features (r18.ts on the 160 renders of the 341
   reference states): finiteness, mean/std ranges, matched-vs-shuffled cosine; same numbers for the
   relation_dino_v1 D6@224 path as a reference.
c. r18.ts at 160: output shape, dtype, value range, agreement with the eager ResNet-18 it was traced from,
   batch-size independence.
usage (from relation_r23_160, env_rel.sh sourced): $PY entry/check_r23_160.py <out_dir>
"""
import importlib.util, json, os, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch, torch.nn.functional as F, cv2

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT.parent / "relation_dino_v1"
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
DEV = "cuda"
import tagged_view, mesh_render, relation
assert tagged_view.N == 160 and relation.IMAGE == 160 and relation.ENCODER == "r18.ts"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


# 224 renderer = the unchanged relation_dino_v1 one (via the bench copy, which only differs in file paths).
sys.path.insert(0, str(ROOT.parent / "bench_vision"))
mr224 = importlib.import_module("mr224")
# Unfixed 160 renderer: our renderer with the literal 223 put back (scratch copy, not used for training).
buggy_src = Path(mesh_render.__file__).read_text().replace("wp.min(_LAST,", "wp.min(223,")
buggy_path = Path(os.environ.get("TMPDIR", "/tmp")) / "mesh_render_buggy160.py"
buggy_path.write_text(buggy_src.replace('Path(__file__).resolve().parents[1]/"data/scene.mjb"', f'Path("{ROOT}/data/scene.mjb")'))
mr_bug = load("mesh_render_buggy160", buggy_path)

z = np.load(ROOT / "data/traj.npz")
K = len(z["q_ref"]); assert K == 341


def state(ix):
    ix = np.asarray(ix)
    return SimpleNamespace(finger_q=torch.tensor(z["q_ref"][ix], device=DEV).float(),
                           wrist_pose=torch.tensor(z["wrist_pose_ref"][ix], device=DEV).float(),
                           object_pose=torch.tensor(z["object_pose_ref"][ix], device=DEV).float()), \
        torch.tensor(z["object_pose_ref"][ix, :3], device=DEV).float()


def render_all(fn, batch=128):
    out = []
    for s in range(0, K, batch):
        st, c = state(range(s, min(K, s + batch)))
        out.append(fn(st, c))
    return torch.cat(out)


rep = {}
with torch.no_grad():
    # ---- a. rendering ----
    a = {}
    for name, fn in (("fixed", mesh_render.render), ("unfixed_223", mr_bug.render)):
        whole = render_all(fn, batch=K)                         # all 341 in one batch
        alone = torch.cat([fn(*state([k])) for k in range(K)])  # one at a time
        d = (whole - alone).abs()
        a[name] = dict(batch_vs_alone_max_abs=float(d.max()), frames_differing=int((d.flatten(1).amax(1) > 0).sum()),
                       pixels_differing=int((d.amax(1) > 0).sum()))
        if name == "fixed":
            img160 = alone
    img224 = render_all(mr224.render)
    down = torch.from_numpy(np.stack([cv2.resize(x, (160, 160), interpolation=cv2.INTER_AREA)
                                      for x in img224.permute(0, 2, 3, 1).cpu().numpy()])).permute(0, 3, 1, 2).to(DEV)
    diff = (img160 - down).abs().mean(1)                         # per-pixel mean over RGB
    a["vs_224_area_down"] = dict(mean_abs=round(float(diff.mean()), 3), p50=float(diff.median()),
                                 p99=round(float(diff.flatten().kthvalue(int(.99 * diff.numel())).values), 2),
                                 frac_gt_30=round(float((diff > 30).float().mean()), 5),
                                 worst_frame=int(diff.flatten(1).mean(1).argmax()),
                                 worst_frame_mean_abs=round(float(diff.flatten(1).mean(1).max()), 3))
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11))
    ids = lambda im: [] if (r := det.detectMarkers(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY))[1]) is None else sorted(int(v) for v in r.ravel())
    u8 = lambda t: t.clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    i160, i224 = u8(img160), u8(img224)
    hum = np.load(ROOT / "data_dual/human_crops.npz")["crops"]
    assert hum.shape == (341, 8, 160, 160, 3), hum.shape
    a["tag_ids"] = {f"k{k}": dict(sim224=ids(i224[k]), sim160=ids(i160[k]), human160=ids(hum[k, 0])) for k in (0, 120, 240)}
    a["tag_decoded_frames_of_341"] = dict(sim224=sum(bool(ids(x)) for x in i224), sim160=sum(bool(ids(x)) for x in i160),
                                          human160=sum(bool(ids(x)) for x in hum[:, 0]))
    bug = u8(render_all(mr_bug.render, batch=K))
    rows = []
    for k in (0, 120, 240):
        up = lambda x: cv2.resize(x, (224, 224), interpolation=cv2.INTER_NEAREST)
        rows.append(np.hstack([i224[k], up(i160[k]), up(bug[k]), up(hum[k, 0])]))
    fig = np.vstack(rows)[:, :, ::-1].copy()
    for j, t in enumerate(("224 (relation_dino_v1)", "160 fixed", "160 unfixed (223)", "human 160")):
        cv2.putText(fig, t, (6 + 224 * j, 16), cv2.FONT_HERSHEY_SIMPLEX, .45, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.imwrite(str(OUT / "render_160.png"), fig)
    rep["a_render"] = a

    # ---- c. encoder at 160 ----
    enc = torch.jit.load(str(ROOT / "data/r18.ts"), map_location=DEV).eval()
    sys.path.insert(0, str(ROOT.parents[2] / "docs/experiments/s0_rgb_direct_20261216/extended"))
    import layers as L
    eager = L.encoder("r18")
    x = img160[:128]
    y = enc(x)
    xn = ((x.float() / 255 - L.mu) / L.sd).half().contiguous(memory_format=torch.channels_last)
    h2 = eager[:-1](xn); h3 = eager[-1](h2)
    ye = torch.cat((L.pool(h2), L.pool(h3)), -1)
    y1 = torch.cat([enc(x[i:i + 1]) for i in range(8)])
    c = dict(input=list(x.shape), output=list(y.shape), dtype=str(y.dtype), layer2_map=list(h2.shape[1:]), layer3_map=list(h3.shape[1:]),
             min=float(y.min()), max=float(y.max()), mean=round(float(y.float().mean()), 4), std=round(float(y.float().std()), 4),
             finite=bool(y.isfinite().all()), max_abs_vs_eager=float((y.float() - ye.float()).abs().max()),
             max_abs_batch1_vs_batch128=float((y1.float() - y[:8].float()).abs().max()))
    rep["c_encoder"] = c

    # ---- b. human bank vs robot features ----
    def stats(t):
        t = t.float()
        ch_mean, ch_std = t.mean((0, 1)), t.std((0, 1))
        return dict(finite=bool(t.isfinite().all()), mean=round(float(t.mean()), 4), std=round(float(t.std()), 4),
                    min=round(float(t.min()), 3), max=round(float(t.max()), 3),
                    channel_mean_range=[round(float(ch_mean.min()), 3), round(float(ch_mean.max()), 3)],
                    channel_std_range=[round(float(ch_std.min()), 3), round(float(ch_std.max()), 3)])

    def path(encoder_file, robot_imgs, crops):
        m = torch.jit.load(str(ROOT / "data" / encoder_file), map_location=DEV).eval()
        tok = lambda im: F.layer_norm(m(im).float(), (384,))       # relation.RelationPolicy.tokens
        H = torch.cat([tok(torch.from_numpy(c).to(DEV).flatten(0, 1).permute(0, 3, 1, 2).float()).half()
                       for c in np.array_split(crops, 22)]).view(341, 8, 64, 384)
        R = torch.cat([tok(robot_imgs[s:s + 128]).half() for s in range(0, K, 128)])
        raw = torch.cat([m(robot_imgs[s:s + 128]).float() for s in range(0, K, 128)])
        h0 = F.normalize(H[:, 0].flatten(1).float(), dim=1); r = F.normalize(R.flatten(1).float(), dim=1)
        hh = F.normalize(H[:, 0].flatten(1).float(), dim=1)
        cos = r @ h0.T                                              # robot k vs human j
        matched = cos.diagonal()
        far = torch.tensor([[abs(i - j) >= 40 for j in range(K)] for i in range(K)], device=DEV)
        rank = (cos > matched[:, None]).sum(1).float()              # 0 = matched human frame is the closest
        aug = F.cosine_similarity(H[:, 0].flatten(1).float(), H[:, 1:].flatten(2).float().transpose(0, 1), dim=-1)
        return dict(human_bank=stats(H.flatten(0, 1)), robot=stats(R), robot_raw_encoder_output=stats(raw),
                    cos_robot_human_matched_mean=round(float(matched.mean()), 4),
                    cos_robot_human_far_mean=round(float(cos[far].mean()), 4),
                    robot_to_human_rank_median=float(rank.median()),
                    cos_human_clean_vs_augmented_mean=round(float(aug.mean()), 4),
                    cos_human_k_vs_far_mean=round(float((hh @ hh.T)[far].mean()), 4))
    old_crops = np.load(OLD / "data_dual/human_crops.npz")["crops"]
    rep["b_features"] = {"R23@160 (this)": path("r18.ts", img160, hum), "D6@224 (relation_dino_v1)": path("dino.ts", img224, old_crops)}
    # crop consistency: new 160 recrop vs old 224 crop area-downsampled
    od = np.stack([cv2.resize(x, (160, 160), interpolation=cv2.INTER_AREA) for x in old_crops[:, 0]])
    rep["human_recrop_vs_224_area_down_mean_abs"] = round(float(np.abs(od.astype(float) - hum[:, 0]).mean()), 3)
    new_meta = np.load(ROOT / "data_dual/human_crops.npz")["meta"]; old_meta = np.load(OLD / "data_dual/human_crops.npz")["meta"]
    rep["human_jitter_params_identical"] = bool(np.array_equal(new_meta, old_meta))

(OUT / "static_checks.json").write_text(json.dumps(rep, indent=1))
print(json.dumps(rep, indent=1), flush=True)
os._exit(0)
