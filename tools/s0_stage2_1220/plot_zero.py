"""Plot nominal closed loops and dev counts from already recorded S0 rollouts.

Run from the Stage 2 directory: python -B plot_zero.py --base evals/zero_fixed
Requires Pillow and Noto Sans CJK, no simulation or policy runtime.
"""
from argparse import ArgumentParser
from functools import lru_cache
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


N = 944
LEVELS = (
    ("L0", "完整表面", "#3468bc", "#e7effd"),
    ("L1a", "单视角 · 正面混采", "#087f79", "#dff3ee"),
    ("L1b", "单视角 · 加入遮挡", "#ac5820", "#faebdc"),
)
INK, MUTED, GUIDE, LIMIT = "#192c45", "#526881", "#dce4ed", "#b53e5d"
PAGE, PAPER = "#f4f7fa", "#ffffff"
W, H, SCALE = 1480, 1170, 2


@lru_cache(None)
def font(size, bold):
    weight = "Bold" if bold else "Regular"
    return ImageFont.truetype(
        f"/usr/share/fonts/opentype/noto/NotoSansCJK-{weight}.ttc", size * SCALE, index=2)


def read(path):
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not {"steps", "complete", "final_ok"}.issubset(data):
        raise ValueError(f"Expected a finished single-case JSON in {path}")
    return data


def load(folder):
    nominal = [read(folder / f"nominal_{i}.json") for i in range(3)]
    dev = [read(folder / f"dev_{i:02}.json") for i in range(24)]
    row = nominal[0]
    traces = {}
    for name in ("pos", "rot", "nbox"):
        trace = (row or {}).get("trace", {})
        v = trace.get(name, (row or {}).get(name))
        if isinstance(v, (int, float)) and name == "nbox":
            v = [v] * int(row["steps"])
        if v is None or len(v) == 0:
            traces[name] = []
            continue
        if len(v) > N or len(v) != int(row["steps"]):
            raise ValueError(f"{folder}/{name} trace has {len(v)} rows for {row['steps']} controls")
        traces[name] = [float(y) for y in v]
        if not all(math.isfinite(y) and y >= 0 for y in traces[name]):
            raise ValueError(f"{folder}/{name} contains non-finite or negative data")
    return row, [d for d in dev if d], [r for r in nominal if r], traces


def scale_max(data, name, floor):
    peak = max([floor] + [max(row[3][name], default=0) for row in data])
    for unit in (1, 5, 10, 20, 25, 50, 100, 200, 500, 1000):
        if peak / unit <= 8:
            return int(math.ceil(peak * 1.02 / unit) * unit)
    return int(math.ceil(peak * 1.02))


def plot(base,ids=None):
    data = [load(base / level) for level, *_ in LEVELS]
    if ids is not None:
        data = [(row,[d for d in dev if d["id"] - 9000000 in ids], reps, traces) for row,dev,reps,traces in data]
        prev=json.loads(Path("checks/cpu_dev.json").read_text())["cases"]
        shown={d['id']-9000000 for d in data[0][1]}
        data[0][1].extend(prev[i] for i in ids if 1<=i<=19 and i not in shown)
    if not any(row or dev or nominal for row, dev, nominal, _ in data):
        raise SystemExit(f"No available nominal or dev cases in {base}")

    image = Image.new("RGB", (W * SCALE, H * SCALE), PAGE)
    draw = ImageDraw.Draw(image)

    def xy(x, y):
        return round(x * SCALE), round(y * SCALE)

    def label(x, y, value, size=17, color=INK, bold=False, anchor="lt"):
        draw.text(xy(x, y), str(value), fill=color, font=font(size, bold), anchor=anchor)

    def rect(x0, y0, x1, y1, color, radius=0):
        draw.rounded_rectangle((*xy(x0, y0), *xy(x1, y1)), radius*SCALE, fill=color)

    def line(x0, y0, x1, y1, color, width=1):
        draw.line([xy(x0, y0), xy(x1, y1)], fill=color, width=round(width*SCALE))

    def dot(x, y, color, radius=4):
        draw.ellipse((*xy(x-radius, y-radius), *xy(x+radius, y+radius)), fill=color)

    def dashed(x0, y, x1):
        for j in range(x0, x1, 11):
            line(j, y, min(j+6, x1), y, LIMIT, 1.5)

    label(40, 25, "S0    /    STAGE 2     •     D435", 16, "#0a716c", True)
    label(40, 57, "单视角与遮挡下的零样本闭环", 36, INK, True)
    label(1440, 31, "冻结 S1-D@R8    ·    摩擦系数 0.22    ·    50 Hz", 19, INK, True, "rt")
    label(1440, 69, "标准轨迹 944 拍    /    当前手物 1,024 点    /    目标物体 256 点", 17, MUTED, False, "rt")

    for j, (tag, name, color, tint) in enumerate(LEVELS):
        x = 40 + j * 472
        row, dev, repeats, traces = data[j]
        rect(x, 121, x+456, 337, PAPER, 14)
        rect(x+20, 139, x+94, 176, tint, 8)
        label(x+57, 157, tag, 22, color, True, "mm")
        label(x+110, 145, name, 21, INK, True)
        if row:
            steps = int(row["steps"])
            finished = row["complete"] and steps == N
            status = "末拍达标" if finished and row["final_ok"] else (
                "末拍超差" if finished else "提前终止")
            label(x+20, 192, f"{steps} / {N} 拍", 29, color, True)
            label(x+435, 202, status, 18, "#087967" if finished and row["final_ok"] else LIMIT, True, "rt")
            rect(x+20, 236, x+436, 243, "#e8edf4", 3)
            if steps:
                rect(x+20, 236, x+20+416*steps/N, 243, color, 3)
        else:
            label(x+20, 198, "标准轨迹首次结果待出", 19, MUTED)
        successes = sum(r["complete"] and r["steps"] == N and r["final_ok"] for r in repeats)
        passed = sum(bool(r["complete"]) for r in dev)
        items = [
            ("标准达标拍", str(row["ok"]) if row and "ok" in row else "—"),
            ("配对工况完成", f"{passed} / {len(dev)}" if dev else "待测"),
            ("标准复测通过", f"{successes} / {len(repeats)}" if repeats else "待测"),
        ]
        for off, (a, b) in zip((20, 150, 310), items):
            label(x+off, 261, a, 15, MUTED)
            label(x+off, 291, b, 22, INK, True)

    panels = (
        ("pos", "位置误差", "mm", 10, 20),
        ("rot", "旋转误差", "°", 15, 30),
        ("nbox", "当前点云中的方块点数", "点", None, 256),
    )
    for idx, (name, title, unit, limit, floor) in enumerate(panels):
        top = 393 + 232*idx
        bottom = top+158
        upper = scale_max(data, name, floor)
        label(40, top-40, title + "  /  " + unit, 21, INK, True)
        if limit:
            dashed(1267, top-29, 1302)
            label(1313, top-38, f"达标线 {limit} {unit}", 16, LIMIT, True)
        else:
            label(1440, top-38, "仿真标签仅用于统计，策略看不到类别", 16, MUTED, False, "rt")
        for j, (_, _, color, tint) in enumerate(LEVELS):
            x = 40+j*472
            x0, x1 = x+51, x+433
            series = data[j][3][name]
            tx = lambda k: x0+(x1-x0)*k/(N-1)
            ty = lambda val: bottom-(bottom-top)*val/upper
            rect(x, top-6, x+456, bottom+40, PAPER, 11)
            if series and len(series)<N:
                rect(tx(len(series)-1),top+7,x1,bottom,"#f0f3f7")
            for step in (1, 250, 500, 750, 944):
                t = tx(step-1)
                line(t, top+8, t, bottom, GUIDE, .5)
                label(t, bottom+11, step, 14, MUTED, False, "mt")
            for val in (0, upper*0.5, upper):
                y = ty(val)
                if val != upper:
                    line(x0,y,x1,y,GUIDE)
                if not limit or abs(y-ty(limit))>17:
                    label(x0-8, y+4 if val==upper else y, f"{val:g}", 14, MUTED, False, "rm")
            if limit:
                label(x0-8,ty(limit),limit,14,LIMIT,True,"rm")
                dashed(x0,ty(limit),x1)
            if not series:
                label((x0+x1)/2,(top+bottom)/2,"暂无曲线",16,MUTED,False,"mm")
                continue
            end = tx(len(series)-1)
            if len(series)<N:
                for y in range(top+8,bottom,7):
                    line(end, y, end, min(y+3,bottom), MUTED)
                if x1-end>85:
                    label((end+x1)/2,top+22,f"止于 {len(series)} 拍",14,MUTED,False,"mt")
            if len(series)>1:
                draw.line([xy(tx(i),ty(value)) for i,value in enumerate(series)],
                          fill=color,width=3,joint="curve")
            dot(end,ty(series[-1]),color)

    label(40, 1073, "横轴为控制拍，第 1–944 拍。曲线取首次标准轨迹，灰色区表示已终止。标准成功要求跑完且末拍同时满足两个阈值。", 17, INK)
    label(40, 1108, "配对组含 1 次标准轨迹和不同起始条件、推扰工况。标准轨迹共跑 3 次，确定性重跑仅检查一致性。", 17, MUTED)
    image.resize((W,H),Image.Resampling.LANCZOS).save(base/"overview.png")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("evals/zero_fixed"))
    parser.add_argument("--paired", action="store_true")
    args=parser.parse_args()
    plot(args.base,ids=json.loads((args.base/"summary.json").read_text())["indices"] if args.paired else None)
