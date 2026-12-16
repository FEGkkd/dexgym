"""Vision-path timing at batch 128 (FP16), interleaved across configurations, while R4096 trains.
Wuji mesh + tag renderer of relation_dino_v1 at several resolutions (same 0.20 m object-centred window),
preprocessing (x/255, ImageNet mean/std, half), and encoders:
  D6  DINOv2-S/14 first 6 blocks (timm architecture; random weights, timing only; 224 is also run as the real data/dino.ts)
  R23 ResNet-18 layer2+layer3 pooled to 8x8 (torchvision architecture; 224 also run as data/r18.ts)
  CNN 3 conv layers 16/32/64, stride 2, ELU, then linear to 128 (Super Visual Mimic style; random init)
Also saves k=0/120/240 renders per resolution and checks whether OpenCV can decode the cube tags.
Run with the training interpreter and PYTHONPATH (see run.sh). Inference only, no training.
"""
import importlib, json, os, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "relation_dino_v1"
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)
DEV = "cuda"
BATCH = 128
ROUNDS = int(os.environ.get("ROUNDS", 8))
REPS = 8
torch.cuda.set_per_process_memory_fraction(4.0 / 31.4)          # stay under ~4 GiB of torch allocations
torch.backends.cudnn.benchmark = True


def smi():
    return subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
                          capture_output=True, text=True).stdout.strip()


def train_tail():
    rows = [json.loads(l) for l in open(ROOT / "runs/R4096/metrics.jsonl")]
    return rows[-1]["it"], rows[-1]["secs"], time.time()


log = dict(smi_before=smi(), train_before=train_tail())
z = np.load(ROOT / "data/traj.npz")
g = torch.Generator().manual_seed(0)
idx = torch.randint(0, 341, (BATCH,), generator=g).numpy()


def state(ix):
    return SimpleNamespace(finger_q=torch.tensor(z["q_ref"][ix], device=DEV).float(),
                           wrist_pose=torch.tensor(z["wrist_pose_ref"][ix], device=DEV).float(),
                           object_pose=torch.tensor(z["object_pose_ref"][ix], device=DEV).float())


S = state(idx)
C = torch.tensor(z["object_pose_ref"][idx, :3], device=DEV).float()
RES = [224, 160, 112, 96, 64]
render = {n: importlib.import_module(f"mr{n}").render for n in RES}
mu = torch.tensor([.485, .456, .406], device=DEV)[None, :, None, None]
sd = torch.tensor([.229, .224, .225], device=DEV)[None, :, None, None]


def prep(x, cl):
    y = ((x / 255 - mu) / sd).half()
    return y.contiguous(memory_format=torch.channels_last) if cl else y


def pool8(x):
    return F.adaptive_avg_pool2d(x.float(), 8).half().flatten(2).transpose(1, 2)


class D6(nn.Module):
    def __init__(self, n):
        super().__init__()
        import timm
        m = timm.create_model("vit_small_patch14_dinov2", pretrained=False, img_size=n, num_classes=0)
        m.blocks = m.blocks[:6]
        self.m = m.eval().half().to(DEV)
        self.g = n // 14

    def forward(self, x):
        m = self.m
        t = m.norm(m.blocks(m.norm_pre(m.patch_drop(m._pos_embed(m.patch_embed(x))))))[:, 1:]
        t = t.transpose(1, 2).reshape(len(x), 384, self.g, self.g)
        return pool8(t)


class R23(nn.Module):
    def __init__(self):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet18()
        self.a = nn.Sequential(*list(r.children())[:-4])          # ... layer2
        self.b = list(r.children())[-4]                            # layer3
        self.to(device=DEV, dtype=torch.float16, memory_format=torch.channels_last).eval()

    def forward(self, x):
        y = self.a(x)
        return torch.cat((pool8(y), pool8(self.b(y))), -1)


class CNN(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.c = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.ELU(), nn.Conv2d(16, 32, 3, 2, 1), nn.ELU(),
                               nn.Conv2d(32, 64, 3, 2, 1), nn.ELU(), nn.Flatten())
        with torch.no_grad():
            k = self.c(torch.zeros(1, 3, n, n)).shape[1]
        self.l = nn.Linear(k, 128)
        self.to(device=DEV, dtype=torch.float16, memory_format=torch.channels_last).eval()

    def forward(self, x):
        return self.l(self.c(x))


class TS(nn.Module):           # the exported training encoders take raw 0..255 float and normalise inside
    def __init__(self, name):
        super().__init__()
        self.m = torch.jit.load(str(ROOT / "data" / f"{name}.ts"), map_location=DEV).eval()

    def forward(self, x):
        return self.m(x)


def dino_res(n):  # patch 14: 224 -> 16x16, 160 -> 168 (12x12), 112 -> 8x8
    return {224: 224, 160: 168, 112: 112}[n]


configs = []
for n in (224, 160, 112):
    configs.append(dict(name=f"D6@{dino_res(n)}", res=dino_res(n), render_res=n, enc=D6(dino_res(n)), cl=False))
    configs.append(dict(name=f"R23@{n}", res=n, render_res=n, enc=R23(), cl=True))
    configs.append(dict(name=f"CNN@{n}", res=n, render_res=n, enc=CNN(n), cl=True))
for n in (96, 64):
    configs.append(dict(name=f"CNN@{n}", res=n, render_res=n, enc=CNN(n), cl=True))
configs.append(dict(name="D6ts@224 (data/dino.ts)", res=224, render_res=224, enc=TS("dino"), cl=None))
configs.append(dict(name="R23ts@224 (data/r18.ts)", res=224, render_res=224, enc=TS("r18"), cl=None))


@torch.no_grad()
def step(c, times):
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    ev[0].record()
    img = render[c["render_res"]](S, C)
    if c["res"] != c["render_res"]:                       # DINO at 168 for the 160 bucket
        img = F.interpolate(img, size=(c["res"], c["res"]), mode="bilinear", align_corners=False)
    ev[1].record()
    x = img if c["cl"] is None else prep(img, c["cl"])
    ev[2].record()
    y = c["enc"](x)
    ev[3].record()
    torch.cuda.synchronize()
    for k, (a, b) in zip(("render", "prep", "encode"), zip(ev[:-1], ev[1:])):
        times[k].append(a.elapsed_time(b))
    return y


T = {c["name"]: dict(render=[], prep=[], encode=[]) for c in configs}
for c in configs:                                      # warm-up, shapes, memory
    for _ in range(3):
        y = step(c, dict(render=[], prep=[], encode=[]))
    c["out_shape"] = list(y.shape)
for r in range(ROUNDS):
    order = configs if r % 2 == 0 else configs[::-1]  # alternate order to spread contention
    for c in order:
        for _ in range(REPS):
            step(c, T[c["name"]])
log["torch_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
log["smi_after"] = smi()
log["train_after"] = train_tail()

res = {}
for c in configs:
    t = {k: np.array(v) for k, v in T[c["name"]].items()}
    tot = t["render"] + t["prep"] + t["encode"]
    res[c["name"]] = dict(res=c["res"], out_shape=c["out_shape"],
                          **{f"{k}_ms_p50": round(float(np.median(v)), 3) for k, v in t.items()},
                          **{f"{k}_ms_p95": round(float(np.percentile(v, 95)), 3) for k, v in t.items()},
                          total_ms_p50=round(float(np.median(tot)), 3), total_ms_p95=round(float(np.percentile(tot, 95)), 3),
                          images_per_s=round(BATCH / float(np.median(tot)) * 1000), encode_images_per_s=round(BATCH / float(np.median(t["encode"])) * 1000),
                          n=len(tot))
base = res["D6ts@224 (data/dino.ts)"]["total_ms_p50"]
for v in res.values():
    v["speedup_vs_D6ts224_total"] = round(base / v["total_ms_p50"], 2)
    v["speedup_vs_D6ts224_encode"] = round(res["D6ts@224 (data/dino.ts)"]["encode_ms_p50"] / v["encode_ms_p50"], 2)

# Legibility: renders at k = 0, 120, 240 for each resolution, and the human crop downsampled.
det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11))
crops = np.load(ROOT / "data_dual/human_crops.npz", mmap_mode=None)["crops"][[0, 120, 240], 0] \
    if (ROOT / "data_dual/human_crops.npz").exists() else None


def decode(im):
    g_ = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    a = det.detectMarkers(g_)[1]
    up = det.detectMarkers(cv2.resize(g_, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC))[1]
    f = lambda i: [] if i is None else sorted(int(v) for v in i.ravel())
    return f(a), f(up)


legible = {}
ks = [0, 120, 240]
s3 = state(np.array(ks)); c3 = torch.tensor(z["object_pose_ref"][ks, :3], device=DEV).float()
rows = []
for n in RES:
    im = render[n](s3, c3).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    hum = [cv2.resize(h, (n, n), interpolation=cv2.INTER_AREA) for h in crops] if crops is not None else None
    legible[n] = {f"k{k}": dict(sim_native=decode(im[i])[0], sim_upscaled4x=decode(im[i])[1],
                                human_native=decode(hum[i])[0] if hum else None, human_upscaled4x=decode(hum[i])[1] if hum else None)
                  for i, k in enumerate(ks)}
    row = np.hstack([cv2.resize(x, (224, 224), interpolation=cv2.INTER_NEAREST) for x in list(im) + (hum or [])])
    row = cv2.copyMakeBorder(row[:, :, ::-1], 22, 2, 0, 0, cv2.BORDER_CONSTANT, value=(250, 250, 250))
    cv2.putText(row, f"{n}px (nearest-upscaled for display): sim k=0,120,240 | human k=0,120,240", (6, 16),
                cv2.FONT_HERSHEY_SIMPLEX, .45, (20, 20, 20), 1, cv2.LINE_AA)
    rows.append(row)
cv2.imwrite(str(OUT / "legibility.png"), np.vstack(rows))
log.update(results=res, legibility=legible, batch=BATCH, rounds=ROUNDS, reps=REPS, gpu=torch.cuda.get_device_name())
(OUT / "bench.json").write_text(json.dumps(log, indent=1))
for k, v in res.items():
    print(f"{k:26s} out={v['out_shape']} render {v['render_ms_p50']:.2f} prep {v['prep_ms_p50']:.2f} enc {v['encode_ms_p50']:.2f} "
          f"total {v['total_ms_p50']:.2f} ms  {v['images_per_s']}/s  x{v['speedup_vs_D6ts224_total']} (enc x{v['speedup_vs_D6ts224_encode']})", flush=True)
print(json.dumps(legible), flush=True)
print(log["smi_before"], "|", log["smi_after"], log["torch_peak_gib"], log["train_before"], log["train_after"], flush=True)
sys.stdout.flush()
os._exit(0)
